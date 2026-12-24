//! Bounded symbolic interpretation of the Lua AST.
//!
//! Supports lexical scopes, closures, table identity,
//! namespace functions and effect initialization.
//!
//! Unknown runtime behavior is rejected rather than guessed.

use super::{
    callbacks::Functions,
    constants::{self, Constants},
    effects::Effects,
    symbols::Symbols,
    values::{
        assignment_values, expand_expression_list, CompileResult, Constant, FunctionHandle,
        TableHandle, Value,
    },
};

use crate::duel_ai::dataset_builder::lua::{Expr, Stmt};

use std::collections::BTreeMap;

const MAX_STEPS: usize = 100_000;
const MAX_DEPTH: usize = 128;
const MAX_TABLES: usize = 4096;
const MAX_TABLE_ENTRIES: usize = 4096;

// ---------------------------------------------------------
// Execution flow
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) enum Flow {
    Continue,
    Return(Vec<Value>),
}

// ---------------------------------------------------------
// Table storage
// ---------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum TableKey {
    Integer(i64),
    String(String),
    Boolean(bool),
}

#[derive(Clone, Debug, Default)]
struct Table {
    entries: BTreeMap<TableKey, Value>,
}

#[derive(Clone, Debug, Default)]
struct Tables {
    entries: Vec<Table>,
}

impl Tables {
    fn create(&mut self) -> CompileResult<TableHandle> {
        if self.entries.len() >= MAX_TABLES {
            return Err("symbolic table budget exceeded".into());
        }

        let handle = TableHandle(self.entries.len() as u32);

        self.entries.push(Table::default());

        Ok(handle)
    }

    fn get(&self, handle: TableHandle) -> CompileResult<&Table> {
        self.entries
            .get(handle.0 as usize)
            .ok_or_else(|| "invalid table handle".into())
    }

    fn get_mut(&mut self, handle: TableHandle) -> CompileResult<&mut Table> {
        self.entries
            .get_mut(handle.0 as usize)
            .ok_or_else(|| "invalid table handle".into())
    }

    fn read(&self, handle: TableHandle, key: &TableKey) -> CompileResult<Value> {
        Ok(self
            .get(handle)?
            .entries
            .get(key)
            .cloned()
            .unwrap_or(Value::Nil))
    }

    fn write(&mut self, handle: TableHandle, key: TableKey, value: Value) -> CompileResult<()> {
        let table = self.get_mut(handle)?;

        if value.is_nil() {
            table.entries.remove(&key);

            return Ok(());
        }

        if table.entries.len() >= MAX_TABLE_ENTRIES && !table.entries.contains_key(&key) {
            return Err("symbolic table entry budget exceeded".into());
        }

        table.entries.insert(key, value);

        Ok(())
    }

    fn length(&self, handle: TableHandle) -> CompileResult<i64> {
        let table = self.get(handle)?;

        let mut length = 0i64;

        while table.entries.contains_key(&TableKey::Integer(length + 1)) {
            length += 1;
        }

        // Lua length is ambiguous for tables containing holes.
        // Reject those cases rather than choosing a boundary.

        if table.entries.keys().any(|key| {
            matches!(
                key,
                TableKey::Integer(index)
                    if *index > length
            )
        }) {
            return Err("ambiguous sparse table length".into());
        }

        Ok(length)
    }
}

// ---------------------------------------------------------
// Assignment destinations
// ---------------------------------------------------------

#[derive(Clone, Debug)]
enum Destination {
    Binding(super::values::BindingHandle),
    Global(String),
    Table(TableHandle, TableKey),
}

// ---------------------------------------------------------
// Interpreter
// ---------------------------------------------------------

pub(crate) struct Interpreter {
    pub(crate) symbols: Symbols,
    pub(crate) constants: Constants,
    pub(crate) functions: Functions,
    pub(crate) effects: Effects,

    tables: Tables,

    steps: usize,
    depth: usize,
}

impl Interpreter {
    pub(crate) fn new(constants: Constants) -> Self {
        Self {
            symbols: Symbols::new(),
            constants,
            functions: Functions::new(),
            effects: Effects::new(),

            tables: Tables::default(),

            steps: 0,
            depth: 0,
        }
    }

    // -----------------------------------------------------
    // Execution limits
    // -----------------------------------------------------

    fn tick(&mut self) -> CompileResult<()> {
        self.steps += 1;

        if self.steps > MAX_STEPS {
            return Err("symbolic execution budget exceeded".into());
        }

        Ok(())
    }

    // -----------------------------------------------------
    // Table helpers
    // -----------------------------------------------------

    pub(crate) fn create_table(&mut self) -> CompileResult<Value> {
        Ok(Value::Table(self.tables.create()?))
    }

    fn table_key(&self, value: Value) -> CompileResult<TableKey> {
        match value {
            Value::Constant(Constant::String(value)) => Ok(TableKey::String(value)),

            Value::Constant(Constant::Boolean(value)) => Ok(TableKey::Boolean(value)),

            Value::Constant(Constant::Integer(_) | Constant::Named(_) | Constant::Flags(_)) => {
                Ok(TableKey::Integer(self.constants.numeric(&value)?))
            }

            _ => Err(format!("unsupported table key: {}", value.kind())),
        }
    }

    fn construct_table(&mut self, fields: &[(Option<Expr>, Expr)]) -> CompileResult<Value> {
        let handle = self.tables.create()?;

        let mut next_index = 1i64;

        for (index, (key, expression)) in fields.iter().enumerate() {
            self.tick()?;

            if let Some(key) = key {
                let key = self.evaluate(key)?.into_single();
                let key = self.table_key(key)?;

                let value = self.evaluate(expression)?.into_single();

                self.tables.write(handle, key, value)?;

                continue;
            }

            let value = self.evaluate(expression)?;

            // Only the final unkeyed expression may expand
            // multiple return values.

            let values = if index + 1 == fields.len() {
                value.into_multiple()
            } else {
                vec![value.into_single()]
            };

            for value in values {
                self.tables
                    .write(handle, TableKey::Integer(next_index), value)?;

                next_index = next_index.checked_add(1).ok_or("table index overflow")?;
            }
        }

        Ok(Value::Table(handle))
    }

    // -----------------------------------------------------
    // Script namespace
    // -----------------------------------------------------

    pub(crate) fn define_script_namespace(
        &mut self,
        name: &str,
        id_name: &str,
        card_id: u64,
    ) -> CompileResult<()> {
        if name == id_name {
            return Err("ambiguous script namespace".into());
        }

        let id = i64::try_from(card_id).map_err(|_| "card ID overflow")?;

        let table = self.create_table()?;

        self.symbols.declare_local(name.to_string(), table)?;

        self.symbols
            .declare_local(id_name.to_string(), Value::integer(id))?;

        Ok(())
    }

    pub(crate) fn script_function(
        &self,
        namespace: &str,
        function: &str,
    ) -> CompileResult<FunctionHandle> {
        let table = self.symbols.get_cloned(namespace)?.as_table()?;

        self.tables
            .read(table, &TableKey::String(function.to_string()))?
            .as_function()
    }

    // -----------------------------------------------------
    // Expression evaluation
    // -----------------------------------------------------

    pub(crate) fn evaluate(&mut self, expression: &Expr) -> CompileResult<Value> {
        self.tick()?;

        if self.depth >= MAX_DEPTH {
            return Err("symbolic expression depth exceeded".into());
        }

        self.depth += 1;

        let result = self.evaluate_inner(expression);

        self.depth -= 1;

        result
    }

    fn evaluate_inner(&mut self, expression: &Expr) -> CompileResult<Value> {
        match expression {
            Expr::Atom(atom) => constants::evaluate_atom(atom, &self.symbols, &self.constants),

            Expr::Unary(operator, operand) => {
                let value = self.evaluate(operand)?.into_single();

                if operator == "#" {
                    if let Value::Table(handle) = value {
                        return Ok(Value::integer(self.tables.length(handle)?));
                    }
                }

                constants::unary(operator, value, &self.constants)
            }

            Expr::Binary(operator, left, right) => {
                let left = self.evaluate(left)?.into_single();

                if operator == "and" || operator == "or" {
                    let truth = left.truthiness().ok_or("runtime logical expression")?;

                    if (operator == "and" && !truth) || (operator == "or" && truth) {
                        return Ok(left);
                    }
                }

                let right = self.evaluate(right)?.into_single();

                constants::binary(operator, left, right, &self.constants)
            }

            Expr::Function(params, body) => {
                let captures = self.symbols.capture_visible();

                let handle = self.functions.register(params, body, captures)?;

                Ok(Value::Function(handle))
            }

            Expr::Call(function, arguments) => {
                let function = self.evaluate(function)?.into_single();

                let arguments = self.evaluate_list(arguments)?;

                self.invoke_value(function, arguments)
            }

            Expr::Field(base, field) => {
                let base = self.evaluate(base)?.into_single();

                match base {
                    Value::Table(handle) => {
                        self.tables.read(handle, &TableKey::String(field.clone()))
                    }

                    Value::Namespace(namespace) => {
                        let name = format!("{namespace}.{field}");

                        if super::gameplay::is_supported_api(&name) {
                            Ok(Value::ApiFunction(name))
                        } else {
                            Err(format!("unknown namespace field: {name}"))
                        }
                    }

                    _ => Err("unsupported symbolic field access".into()),
                }
            }

            Expr::Index(base, index) => {
                let base = self.evaluate(base)?.into_single();

                let handle = base.as_table()?;

                let key = self.evaluate(index)?.into_single();

                let key = self.table_key(key)?;

                self.tables.read(handle, &key)
            }

            Expr::Table(fields) => self.construct_table(fields),

            Expr::Method(receiver, method, arguments) => {
                let receiver = self.evaluate(receiver)?.into_single();

                let arguments = self.evaluate_list(arguments)?;

                self.invoke_method(receiver, method, arguments)
            }
        }
    }

    pub(crate) fn evaluate_list(&mut self, expressions: &[Expr]) -> CompileResult<Vec<Value>> {
        let mut values = Vec::with_capacity(expressions.len());

        for expression in expressions {
            values.push(self.evaluate(expression)?);
        }

        Ok(expand_expression_list(values))
    }

    // -----------------------------------------------------
    // Function execution
    // -----------------------------------------------------

    fn invoke_value(&mut self, function: Value, arguments: Vec<Value>) -> CompileResult<Value> {
        match function {
            Value::Function(handle) => self.invoke(handle, arguments),

            Value::ApiFunction(name) => self.invoke_api(&name, arguments),

            _ => Err(format!("unsupported callable: {}", function.kind())),
        }
    }

    pub(crate) fn invoke(
        &mut self,
        handle: FunctionHandle,
        arguments: Vec<Value>,
    ) -> CompileResult<Value> {
        self.tick()?;

        let function = self.functions.begin(handle, &mut self.symbols, arguments)?;

        let result = self.execute(&function.body);

        let cleanup = self.functions.end(handle, &mut self.symbols);

        cleanup?;

        match result? {
            Flow::Continue => Ok(Value::Multiple(Vec::new())),

            Flow::Return(values) => Ok(Value::Multiple(values)),
        }
    }

    // -----------------------------------------------------
    // Official API calls
    // -----------------------------------------------------

    fn invoke_api(&mut self, name: &str, arguments: Vec<Value>) -> CompileResult<Value> {
        match name {
            "Effect.CreateEffect" => {
                let [source] = arguments.as_slice() else {
                    return Err("CreateEffect arity".into());
                };

                let handle = self.effects.create(source.clone())?;

                Ok(Value::Effect(handle))
            }

            _ => super::gameplay::evaluate_api(name, &arguments, &self.constants),
        }
    }

    fn invoke_method(
        &mut self,
        receiver: Value,
        method: &str,
        arguments: Vec<Value>,
    ) -> CompileResult<Value> {
        if let Value::Table(handle) = receiver {
            let function = self
                .tables
                .read(handle, &TableKey::String(method.to_string()))?;

            let mut actual = Vec::with_capacity(arguments.len() + 1);

            actual.push(Value::Table(handle));
            actual.extend(arguments);

            return self.invoke_value(function, actual);
        }

        if let Value::Effect(handle) = receiver {
            match method {
                "Clone" if arguments.is_empty() => {
                    return Ok(Value::Effect(self.effects.clone_effect(handle)?));
                }

                "GetHandler" if arguments.is_empty() => {
                    return self.effects.source(handle);
                }

                method if method.starts_with("Set") => {
                    self.effects.set(handle, method, arguments)?;

                    return Ok(Value::Multiple(Vec::new()));
                }

                _ => {
                    return Err(format!("unsupported effect method: {method}"));
                }
            }
        }

        if method == "RegisterEffect" {
            let [Value::Effect(handle)] = arguments.as_slice() else {
                return Err("RegisterEffect arguments".into());
            };

            self.effects.register(*handle, &receiver)?;

            return Ok(Value::Multiple(Vec::new()));
        }

        Err(format!(
            "unsupported method {method} on {}",
            receiver.kind()
        ))
    }

    // -----------------------------------------------------
    // Assignment
    // -----------------------------------------------------

    fn destination(&mut self, expression: &Expr) -> CompileResult<Destination> {
        match expression {
            Expr::Atom(name) => {
                if let Some(handle) = self.symbols.resolve(name) {
                    if !self.symbols.is_mutable(handle)? {
                        return Err(format!("immutable binding: {name}"));
                    }

                    return Ok(Destination::Binding(handle));
                }

                if self.constants.contains(name) {
                    return Err(format!("cannot overwrite official constant: {name}"));
                }

                if name == "_ENV" || name == "_G" {
                    return Err("environment mutation unsupported".into());
                }

                Ok(Destination::Global(name.clone()))
            }

            Expr::Field(base, field) => {
                let handle = self.evaluate(base)?.into_single().as_table()?;

                Ok(Destination::Table(handle, TableKey::String(field.clone())))
            }

            Expr::Index(base, key) => {
                let handle = self.evaluate(base)?.into_single().as_table()?;

                let key = self.evaluate(key)?.into_single();

                let key = self.table_key(key)?;

                Ok(Destination::Table(handle, key))
            }

            _ => Err("invalid assignment destination".into()),
        }
    }

    fn write_destination(&mut self, destination: Destination, value: Value) -> CompileResult<()> {
        match destination {
            Destination::Binding(handle) => self.symbols.write(handle, value),

            Destination::Global(name) => self.symbols.assign_global(&name, value, true),

            Destination::Table(handle, key) => self.tables.write(handle, key, value),
        }
    }

    fn execute_assignment(
        &mut self,
        local: bool,
        left: &[Expr],
        right: &[Expr],
    ) -> CompileResult<Flow> {
        if local {
            let names = left
                .iter()
                .map(|expression| match expression {
                    Expr::Atom(name) => Ok(name.clone()),

                    _ => Err("invalid local assignment".to_string()),
                })
                .collect::<CompileResult<Vec<_>>>()?;

            let values = self.evaluate_list(right)?;

            self.symbols.declare_many(&names, values)?;

            return Ok(Flow::Continue);
        }

        // Resolve all destinations before applying writes.
        // This preserves the old table index in assignments
        // such as i, t[i] = i + 1, value.

        let mut destinations = Vec::with_capacity(left.len());

        for expression in left {
            destinations.push(self.destination(expression)?);
        }

        let values = self.evaluate_list(right)?;

        let values = assignment_values(values, destinations.len());

        for (destination, value) in destinations.into_iter().zip(values) {
            self.write_destination(destination, value)?;
        }

        Ok(Flow::Continue)
    }

    // -----------------------------------------------------
    // Function declarations
    // -----------------------------------------------------

    fn declare_function(
        &mut self,
        local: bool,
        name: &Expr,
        params: &[String],
        body: &[Stmt],
    ) -> CompileResult<Flow> {
        if local {
            let Expr::Atom(name) = name else {
                return Err("invalid local function name".into());
            };

            let binding = self.symbols.declare_local(name.clone(), Value::Nil)?;

            let handle = self
                .functions
                .register(params, body, self.symbols.capture_visible())?;

            self.symbols.write(binding, Value::Function(handle))?;

            return Ok(Flow::Continue);
        }

        let destination = self.destination(name)?;

        let handle = self
            .functions
            .register(params, body, self.symbols.capture_visible())?;

        self.write_destination(destination, Value::Function(handle))?;

        Ok(Flow::Continue)
    }

    // -----------------------------------------------------
    // Statement execution
    // -----------------------------------------------------

    pub(crate) fn execute(&mut self, statements: &[Stmt]) -> CompileResult<Flow> {
        for statement in statements {
            self.tick()?;

            match self.execute_statement(statement)? {
                Flow::Continue => {}

                flow @ Flow::Return(_) => {
                    return Ok(flow);
                }
            }
        }

        Ok(Flow::Continue)
    }

    fn execute_scoped(&mut self, statements: &[Stmt]) -> CompileResult<Flow> {
        self.symbols.enter_scope()?;

        let result = self.execute(statements);

        self.symbols.leave_scope()?;

        result
    }

    fn execute_statement(&mut self, statement: &Stmt) -> CompileResult<Flow> {
        match statement {
            Stmt::Assign(local, left, right) => self.execute_assignment(*local, left, right),

            Stmt::Call(expression) => {
                self.evaluate(expression)?;

                Ok(Flow::Continue)
            }

            Stmt::Return(expressions) => Ok(Flow::Return(self.evaluate_list(expressions)?)),

            Stmt::Function(local, name, params, body) => {
                self.declare_function(*local, name, params, body)
            }

            Stmt::If(branches, otherwise) => {
                for (condition, body) in branches {
                    let condition = self.evaluate(condition)?.into_single();

                    let truth = condition
                        .truthiness()
                        .ok_or("runtime-dependent branch unsupported")?;

                    if truth {
                        return self.execute_scoped(body);
                    }
                }

                self.execute_scoped(otherwise)
            }

            Stmt::Loop(kind, header, body) if kind == "do" && header.is_empty() => {
                self.execute_scoped(body)
            }

            Stmt::Loop(kind, _, _) => Err(format!("unsupported symbolic loop: {kind}")),

            Stmt::Marker(marker) => Err(format!("unsupported control-flow marker: {marker}")),
        }
    }
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use crate::duel_ai::dataset_builder::lua;

    #[test]
    fn table_identity_and_indexing() {
        let source = r#"
            local t = {10, 20, 30}
            local alias = t

            alias[2] = 500

            local result = t[2]
        "#;

        let statements = lua::parse(source).unwrap();

        let mut interpreter = Interpreter::new(Constants::new());

        interpreter.execute(&statements).unwrap();

        let result = interpreter.symbols.get_cloned("result").unwrap();

        assert_eq!(result.as_integer().unwrap(), 500);
    }

    #[test]
    fn namespace_function_execution() {
        let source = r#"
            function s.amount()
                return id + 100
            end

            local result = s.amount()
        "#;

        let statements = lua::parse(source).unwrap();

        let mut interpreter = Interpreter::new(Constants::new());

        interpreter.define_script_namespace("s", "id", 500).unwrap();

        interpreter.execute(&statements).unwrap();

        let result = interpreter.symbols.get_cloned("result").unwrap();

        assert_eq!(result.as_integer().unwrap(), 600);
    }

    #[test]
    fn closure_preserves_binding_identity() {
        let source = r#"
            local amount = 100

            local function get_amount()
                return amount
            end

            amount = 500

            local result = get_amount()
        "#;

        let statements = lua::parse(source).unwrap();

        let mut interpreter = Interpreter::new(Constants::new());

        interpreter.execute(&statements).unwrap();

        let result = interpreter.symbols.get_cloned("result").unwrap();

        assert_eq!(result.as_integer().unwrap(), 500);
    }

    #[test]
    fn sparse_table_length_is_rejected() {
        let source = r#"
            local t = {}
            t[1] = 10
            t[3] = 30
            local result = #t
        "#;

        let statements = lua::parse(source).unwrap();

        let mut interpreter = Interpreter::new(Constants::new());

        assert!(interpreter.execute(&statements).is_err());
    }
}

//! DuelZero semantic compiler.
//!
//! Compiler V2 connects:
//!
//! - Official constant definitions
//! - Symbolic Lua interpretation
//! - Script namespaces and helper functions
//! - Lexical closures
//! - Effect registration and lifecycle validation
//! - Typed gameplay lowering
//!
//! The legacy compiler remains available until the
//! symbolic conversion path is fully validated.

pub(crate) mod callbacks;
pub(crate) mod constants;
pub(crate) mod effects;
pub(crate) mod gameplay;
pub(crate) mod lowering;
pub(crate) mod selectors;
pub(crate) mod symbolic;
pub(crate) mod symbols;
pub(crate) mod values;

mod legacy;

use super::lua::{self, Expr, Stmt};

use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

use crate::duel_effect::Cards;

use constants::Constants;
use symbolic::{Flow, Interpreter};
use values::{CompileResult, Value};

pub(crate) const COMPILER_VERSION: u16 = 2;

// ---------------------------------------------------------
// Legacy compiler compatibility
// ---------------------------------------------------------

pub(super) type Properties = BTreeMap<String, Vec<Expr>>;

pub(super) fn known_api(name: &str) -> bool {
    legacy::known_api(name) || gameplay::is_supported_api(name)
}

pub(super) fn registrations(
    body: &[Stmt],
    card: &str,
    namespace: &str,
    id: &str,
) -> CompileResult<Vec<Properties>> {
    legacy::registrations(body, card, namespace, id)
}

pub(super) fn callback(params: &[String], body: &[Stmt]) -> CompileResult<Vec<Stmt>> {
    legacy::callback(params, body)
}

pub(super) fn flags(expression: &Expr) -> CompileResult<BTreeSet<String>> {
    legacy::flags(expression)
}

// ---------------------------------------------------------
// Compiler configuration
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Compiler {
    constants: Constants,
}

impl Compiler {
    pub(crate) fn new(constants: Constants) -> Self {
        Self { constants }
    }

    pub(crate) fn load(card_scripts_root: &Path) -> CompileResult<Self> {
        let path = super::script_loader::constants_path(card_scripts_root)
            .map_err(|error| error.to_string())?;

        let constants = Constants::load_file(path)?;

        Ok(Self::new(constants))
    }

    pub(crate) fn version(&self) -> u16 {
        COMPILER_VERSION
    }

    pub(crate) fn constant_count(&self) -> usize {
        self.constants.len()
    }

    pub(crate) fn constants(&self) -> &Constants {
        &self.constants
    }

    pub(crate) fn interpreter(&self) -> CompileResult<Interpreter> {
        interpreter(self.constants.clone())
    }

    pub(crate) fn compile_initializer(
        &self,
        body: &[Stmt],
        card_parameter: &str,
    ) -> CompileResult<Interpreter> {
        interpret_initializer(body, card_parameter, self.constants.clone())
    }

    pub(crate) fn compile_script(&self, source: &str, card_id: u64) -> CompileResult<Interpreter> {
        let statements = lua::parse(source)?;

        self.compile_program(&statements, card_id)
    }

    pub(crate) fn compile_program(
        &self,
        statements: &[Stmt],
        card_id: u64,
    ) -> CompileResult<Interpreter> {
        interpret_program(statements, card_id, self.constants.clone())
    }
}

// ---------------------------------------------------------
// Interpreter initialization
// ---------------------------------------------------------

pub(crate) fn interpreter(constants: Constants) -> CompileResult<Interpreter> {
    // Collect official arrays before transferring the
    // registry into the interpreter.

    let arrays = constants
        .arrays()
        .map(|(name, values)| (name.to_string(), values.to_vec()))
        .collect::<Vec<_>>();

    let mut interpreter = Interpreter::new(constants);

    // These namespaces represent explicitly supported
    // engine APIs, not arbitrary executable Lua modules.

    for namespace in ["Duel", "Effect", "Card", "aux"] {
        interpreter
            .symbols
            .define_global_constant(namespace, Value::Namespace(namespace.to_string()))?;
    }

    // Official card-ID arrays are represented as actual
    // symbolic tables, preserving indexed access.

    for (name, values) in arrays {
        let fields = values
            .into_iter()
            .map(|value| {
                let expression = if value < 0 {
                    Expr::Unary(
                        "-".to_string(),
                        Box::new(Expr::Atom(value.unsigned_abs().to_string())),
                    )
                } else {
                    Expr::Atom(value.to_string())
                };

                (None, expression)
            })
            .collect::<Vec<_>>();

        let table = interpreter.evaluate(&Expr::Table(fields))?;

        interpreter.symbols.define_global_constant(name, table)?;
    }

    Ok(interpreter)
}

// ---------------------------------------------------------
// Direct initializer interpretation
// ---------------------------------------------------------

pub(crate) fn interpret_initializer(
    body: &[Stmt],
    card_parameter: &str,
    constants: Constants,
) -> CompileResult<Interpreter> {
    let mut interpreter = interpreter(constants)?;

    interpreter
        .symbols
        .declare_local(card_parameter, Value::Cards(Cards::Source))?;

    match interpreter.execute(body)? {
        Flow::Continue => {}

        Flow::Return(values) if values.is_empty() => {}

        Flow::Return(_) => {
            return Err("unexpected initializer return value".into());
        }
    }

    interpreter.effects.validate_complete()?;

    Ok(interpreter)
}

// ---------------------------------------------------------
// Official script namespace declaration
// ---------------------------------------------------------

#[derive(Clone, Debug)]
struct ScriptNamespace {
    name: String,
    id_name: String,
}

fn namespace_declaration(statement: &Stmt) -> CompileResult<ScriptNamespace> {
    // Supported official convention:
    //
    // local s,id=GetID()

    let Stmt::Assign(true, left, right) = statement else {
        return Err("missing script namespace declaration".into());
    };

    let [Expr::Atom(namespace), Expr::Atom(id_name)] = left.as_slice() else {
        return Err("unsupported script namespace bindings".into());
    };

    let [Expr::Call(function, arguments)] = right.as_slice() else {
        return Err("unsupported script namespace initializer".into());
    };

    if !matches!(
        function.as_ref(),
        Expr::Atom(name) if name == "GetID"
    ) || !arguments.is_empty()
    {
        return Err("unsupported script namespace initializer".into());
    }

    if namespace == id_name {
        return Err("duplicate script namespace binding".into());
    }

    for name in [namespace, id_name] {
        if matches!(
            name.as_str(),
            "Duel" | "Effect" | "Card" | "aux" | "_ENV" | "_G" | "GetID"
        ) {
            return Err(format!("reserved script namespace binding: {name}"));
        }
    }

    Ok(ScriptNamespace {
        name: namespace.clone(),
        id_name: id_name.clone(),
    })
}

// ---------------------------------------------------------
// Complete script interpretation
// ---------------------------------------------------------

pub(crate) fn interpret_program(
    statements: &[Stmt],
    card_id: u64,
    constants: Constants,
) -> CompileResult<Interpreter> {
    if card_id == 0 {
        return Err("invalid card ID".into());
    }

    let (first, remaining) = statements.split_first().ok_or("empty card script")?;

    let namespace = namespace_declaration(first)?;

    let mut interpreter = interpreter(constants)?;

    interpreter.define_script_namespace(&namespace.name, &namespace.id_name, card_id)?;

    // Execute the supported top-level declarations.
    //
    // Function bodies are registered as closures.
    // They are not executed until explicitly invoked.
    //
    // Unknown top-level behavior is rejected.

    match interpreter.execute(remaining)? {
        Flow::Continue => {}

        Flow::Return(_) => {
            return Err("unexpected top-level script return".into());
        }
    }

    // Effect objects must originate from the card
    // initializer, not arbitrary top-level execution.

    if interpreter.effects.object_count() != 0 {
        return Err("top-level effect creation unsupported".into());
    }

    let initializer = interpreter.script_function(&namespace.name, "initial_effect")?;

    {
        let function = interpreter.functions.get(initializer)?;

        if function.variadic {
            return Err("variadic card initializer unsupported".into());
        }

        if function.params.len() != 1 {
            return Err("invalid card initializer ABI".into());
        }
    }

    // Invoke initial_effect with the symbolic source card.

    let result = interpreter.invoke(initializer, vec![Value::Cards(Cards::Source)])?;

    match result {
        Value::Multiple(values) if values.is_empty() => {}

        _ => {
            return Err("unexpected card initializer return".into());
        }
    }

    interpreter.effects.validate_complete()?;

    Ok(interpreter)
}

// ---------------------------------------------------------
// Inline integration tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_constants() -> Constants {
        let mut constants = Constants::new();

        // Isolated test values.
        // Production uses the official constant registry.

        constants.insert("EFFECT_TYPE_ACTIVATE", 1).unwrap();

        constants.insert("EVENT_FREE_CHAIN", 2).unwrap();

        constants.insert("EFFECT_TYPE_SINGLE", 4).unwrap();

        constants
    }

    #[test]
    fn symbolic_initializer_registration() {
        let source = r#"
            local e1=Effect.CreateEffect(c)
            e1:SetType(EFFECT_TYPE_ACTIVATE)
            e1:SetCode(EVENT_FREE_CHAIN)
            c:RegisterEffect(e1)
        "#;

        let body = lua::parse(source).unwrap();

        let interpreter = interpret_initializer(&body, "c", fixture_constants()).unwrap();

        assert_eq!(interpreter.effects.registered_count(), 1);
    }

    #[test]
    fn symbolic_effect_clone() {
        let source = r#"
            local e1=Effect.CreateEffect(c)
            e1:SetType(EFFECT_TYPE_SINGLE)

            local e2=e1:Clone()

            c:RegisterEffect(e1)
            c:RegisterEffect(e2)
        "#;

        let body = lua::parse(source).unwrap();

        let interpreter = interpret_initializer(&body, "c", fixture_constants()).unwrap();

        assert_eq!(interpreter.effects.registered_count(), 2);
    }

    #[test]
    fn unknown_api_rejected() {
        let source = "Duel.UnknownFunction()";

        let body = lua::parse(source).unwrap();

        let mut interpreter = interpreter(Constants::new()).unwrap();

        assert!(interpreter.execute(&body).is_err());
    }

    #[test]
    fn compiles_complete_card_script() {
        let source = r#"
            local s,id=GetID()

            function s.initial_effect(c)
                local e1=Effect.CreateEffect(c)

                e1:SetType(EFFECT_TYPE_ACTIVATE)
                e1:SetCode(EVENT_FREE_CHAIN)
                e1:SetOperation(s.operation)

                c:RegisterEffect(e1)
            end

            function s.operation(e,tp)
                Duel.Draw(tp,1,REASON_EFFECT)
            end
        "#;

        let compiler = Compiler::new(fixture_constants());

        let interpreter = compiler.compile_script(source, 12345678).unwrap();

        let effects = interpreter.effects.registered().unwrap();

        assert_eq!(effects.len(), 1);

        let callback = effects[0]
            .resolve_callback("SetOperation", &interpreter.functions)
            .unwrap()
            .unwrap();

        assert_eq!(callback.params.len(), 2);
    }

    #[test]
    fn initializer_can_call_helper_function() {
        let source = r#"
            local s,id=GetID()

            function s.initial_effect(c)
                s.create_effect(c)
            end

            function s.create_effect(c)
                local e1=Effect.CreateEffect(c)

                e1:SetType(EFFECT_TYPE_ACTIVATE)
                e1:SetCode(EVENT_FREE_CHAIN)
                e1:SetCountLimit(1,id)

                c:RegisterEffect(e1)
            end
        "#;

        let compiler = Compiler::new(fixture_constants());

        let interpreter = compiler.compile_script(source, 12345678).unwrap();

        let effects = interpreter.effects.registered().unwrap();

        let count_limit = effects[0].require_property("SetCountLimit").unwrap();

        assert_eq!(count_limit[0].as_integer().unwrap(), 1);

        assert_eq!(count_limit[1].as_integer().unwrap(), 12345678);
    }

    #[test]
    fn official_arrays_are_imported() {
        let mut constants = Constants::new();

        constants
            .insert_array("CARDS_EXAMPLE", vec![100, 200, 300])
            .unwrap();

        let mut interpreter = interpreter(constants).unwrap();

        let statements = lua::parse("local result=CARDS_EXAMPLE[2]").unwrap();

        interpreter.execute(&statements).unwrap();

        let result = interpreter.symbols.get_cloned("result").unwrap();

        assert_eq!(result.as_integer().unwrap(), 200);
    }

    #[test]
    fn missing_initializer_is_rejected() {
        let source = r#"
            local s,id=GetID()

            function s.operation(e,tp)
                return
            end
        "#;

        let compiler = Compiler::new(fixture_constants());

        assert!(compiler.compile_script(source, 12345678).is_err());
    }

    #[test]
    fn unknown_top_level_behavior_is_rejected() {
        let source = r#"
            local s,id=GetID()

            Duel.UnknownFunction()

            function s.initial_effect(c)
                local e1=Effect.CreateEffect(c)

                e1:SetType(EFFECT_TYPE_ACTIVATE)

                c:RegisterEffect(e1)
            end
        "#;

        let compiler = Compiler::new(fixture_constants());

        assert!(compiler.compile_script(source, 12345678).is_err());
    }
}

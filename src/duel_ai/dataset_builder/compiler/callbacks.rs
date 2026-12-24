//! Function identities, lexical captures and callback ABI.
//!
//! Functions preserve lexical binding identity.
//! Callback roles are validated independently from helper calls.

use super::{
    symbols::{Captures, Symbols},
    values::{CompileResult, FunctionHandle, Parameter, Value},
};

use crate::duel_ai::dataset_builder::lua::Stmt;

use std::collections::{BTreeMap, BTreeSet};

const MAX_FUNCTIONS: usize = 4096;
const MAX_CALL_DEPTH: usize = 64;
const MAX_PARAMETERS: usize = 128;

// ---------------------------------------------------------
// Callback roles
// ---------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallbackKind {
    Condition,
    Cost,
    Target,
    Operation,
    Value,
}

impl CallbackKind {
    pub(crate) fn from_setter(setter: &str) -> CompileResult<Self> {
        match setter {
            "SetCondition" => Ok(Self::Condition),
            "SetCost" => Ok(Self::Cost),
            "SetTarget" => Ok(Self::Target),
            "SetOperation" => Ok(Self::Operation),
            "SetValue" => Ok(Self::Value),

            _ => Err(format!("unsupported callback setter: {setter}")),
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::Condition => "condition",
            Self::Cost => "cost",
            Self::Target => "target",
            Self::Operation => "operation",
            Self::Value => "value",
        }
    }

    pub(crate) fn max_parameters(self) -> usize {
        match self {
            Self::Condition => 8,
            Self::Cost => 9,
            Self::Target => 10,
            Self::Operation => 8,

            // SetValue has different ABIs depending on
            // the effect code. It requires separate lowering.
            Self::Value => MAX_PARAMETERS,
        }
    }

    pub(crate) fn supports_activation_abi(self) -> bool {
        matches!(
            self,
            Self::Condition | Self::Cost | Self::Target | Self::Operation
        )
    }
}

// ---------------------------------------------------------
// Function representation
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Function {
    pub(crate) params: Vec<String>,
    pub(crate) body: Vec<Stmt>,
    pub(crate) captures: Captures,
    pub(crate) variadic: bool,
}

impl Function {
    pub(crate) fn parameter_count(&self) -> usize {
        self.params.len()
    }

    pub(crate) fn capture_count(&self) -> usize {
        self.captures.len()
    }

    pub(crate) fn is_variadic(&self) -> bool {
        self.variadic
    }
}

// ---------------------------------------------------------
// Resolved callback
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Callback {
    pub(crate) handle: FunctionHandle,
    pub(crate) kind: CallbackKind,
    pub(crate) params: Vec<String>,
    pub(crate) body: Vec<Stmt>,
    pub(crate) captures: Captures,
}

impl Callback {
    pub(crate) fn arguments(&self) -> CompileResult<Vec<Value>> {
        if !self.kind.supports_activation_abi() {
            return Err("effect-specific callback ABI required".into());
        }

        activation_arguments(self.params.len())
    }

    pub(crate) fn parameter_bindings(&self) -> CompileResult<BTreeMap<String, Parameter>> {
        if !self.kind.supports_activation_abi() {
            return Err("effect-specific callback ABI required".into());
        }

        self.params
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let parameter =
                    Parameter::from_position(index).ok_or("invalid callback parameter")?;

                Ok((name.clone(), parameter))
            })
            .collect()
    }

    /// Read current captured values.
    ///
    /// These are inspection snapshots, not frozen Lua
    /// closure bindings.
    pub(crate) fn captured_values(
        &self,
        symbols: &Symbols,
    ) -> CompileResult<BTreeMap<String, Value>> {
        let mut values = BTreeMap::new();

        for (name, binding) in self.captures.iter() {
            values.insert(name.to_string(), symbols.read_cloned(binding)?);
        }

        Ok(values)
    }
}

// ---------------------------------------------------------
// Function registry
// ---------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct Functions {
    entries: Vec<Function>,
    active: Vec<FunctionHandle>,
}

impl Functions {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(crate) fn call_depth(&self) -> usize {
        self.active.len()
    }

    // -----------------------------------------------------
    // Registration
    // -----------------------------------------------------

    pub(crate) fn register(
        &mut self,
        params: &[String],
        body: &[Stmt],
        captures: Captures,
    ) -> CompileResult<FunctionHandle> {
        if self.entries.len() >= MAX_FUNCTIONS {
            return Err("function budget exceeded".into());
        }

        if params.len() > MAX_PARAMETERS {
            return Err("function parameter budget exceeded".into());
        }

        let variadic = params.last().is_some_and(|p| p == "...");

        let count = params.len() - usize::from(variadic);

        let params = &params[..count];

        let mut names = BTreeSet::new();

        for name in params {
            if !valid_parameter(name) || !names.insert(name.clone()) {
                return Err(format!("invalid function parameter: {name}"));
            }
        }

        let handle = FunctionHandle(self.entries.len() as u32);

        self.entries.push(Function {
            params: params.to_vec(),
            body: body.to_vec(),
            captures,
            variadic,
        });

        Ok(handle)
    }

    pub(crate) fn get(&self, handle: FunctionHandle) -> CompileResult<&Function> {
        self.entries
            .get(handle.0 as usize)
            .ok_or_else(|| format!("unknown function handle: {}", handle.0))
    }

    // -----------------------------------------------------
    // Helper function execution
    // -----------------------------------------------------

    pub(crate) fn begin(
        &mut self,
        handle: FunctionHandle,
        symbols: &mut Symbols,
        arguments: Vec<Value>,
    ) -> CompileResult<Function> {
        if self.active.len() >= MAX_CALL_DEPTH {
            return Err("function call depth exceeded".into());
        }

        if self.active.contains(&handle) {
            return Err("recursive symbolic call unsupported".into());
        }

        let function = self.get(handle)?.clone();

        if function.variadic {
            return Err("variadic function execution unsupported".into());
        }

        symbols.enter_function(function.captures.clone())?;

        if let Err(error) = symbols.declare_many(&function.params, arguments) {
            symbols.leave_function()?;

            return Err(error);
        }

        self.active.push(handle);

        Ok(function)
    }

    pub(crate) fn end(
        &mut self,
        handle: FunctionHandle,
        symbols: &mut Symbols,
    ) -> CompileResult<()> {
        if self.active.last() != Some(&handle) {
            return Err("function stack mismatch".into());
        }

        symbols.leave_function()?;

        self.active.pop();

        Ok(())
    }

    // -----------------------------------------------------
    // Callback resolution
    // -----------------------------------------------------

    pub(crate) fn resolve_callback(
        &self,
        handle: FunctionHandle,
        kind: CallbackKind,
    ) -> CompileResult<Callback> {
        let function = self.get(handle)?;

        if function.variadic {
            return Err(format!("variadic {} callback unsupported", kind.name()));
        }

        if function.params.len() > kind.max_parameters() {
            return Err(format!(
                "invalid {} callback arity: {}",
                kind.name(),
                function.params.len()
            ));
        }

        Ok(Callback {
            handle,
            kind,
            params: function.params.clone(),
            body: function.body.clone(),
            captures: function.captures.clone(),
        })
    }

    pub(crate) fn resolve_setter(&self, setter: &str, value: &Value) -> CompileResult<Callback> {
        let kind = CallbackKind::from_setter(setter)?;

        let handle = value.as_function()?;

        self.resolve_callback(handle, kind)
    }

    // -----------------------------------------------------
    // Callback ABI compatibility
    // -----------------------------------------------------

    pub(crate) fn callback_arguments(&self, handle: FunctionHandle) -> CompileResult<Vec<Value>> {
        let function = self.get(handle)?;

        if function.variadic {
            return Err("unsupported variadic callback ABI".into());
        }

        activation_arguments(function.params.len())
    }

    pub(crate) fn begin_callback(
        &mut self,
        handle: FunctionHandle,
        kind: CallbackKind,
        symbols: &mut Symbols,
    ) -> CompileResult<Function> {
        let callback = self.resolve_callback(handle, kind)?;

        let arguments = callback.arguments()?;

        self.begin(handle, symbols, arguments)
    }
}

// ---------------------------------------------------------
// ABI helpers
// ---------------------------------------------------------

fn activation_arguments(count: usize) -> CompileResult<Vec<Value>> {
    if count > 10 {
        return Err("unsupported callback ABI".into());
    }

    (0..count)
        .map(|index| {
            Parameter::from_position(index)
                .map(Value::Parameter)
                .ok_or_else(|| "invalid callback parameter".into())
        })
        .collect()
}

fn valid_parameter(name: &str) -> bool {
    if matches!(
        name,
        "and"
            | "break"
            | "do"
            | "else"
            | "elseif"
            | "end"
            | "false"
            | "for"
            | "function"
            | "goto"
            | "if"
            | "in"
            | "local"
            | "nil"
            | "not"
            | "or"
            | "repeat"
            | "return"
            | "then"
            | "true"
            | "until"
            | "while"
            | "_ENV"
    ) {
        return false;
    }

    let mut bytes = name.bytes();

    let Some(first) = bytes.next() else {
        return false;
    };

    if !first.is_ascii_alphabetic() && first != b'_' {
        return false;
    }

    bytes.all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn callback_parameters_follow_abi_positions() {
        let mut functions = Functions::new();

        let handle = functions
            .register(
                &["effect".into(), "player".into()],
                &[],
                Captures::default(),
            )
            .unwrap();

        let callback = functions
            .resolve_callback(handle, CallbackKind::Operation)
            .unwrap();

        let bindings = callback.parameter_bindings().unwrap();

        assert_eq!(bindings.get("effect"), Some(&Parameter::Effect));

        assert_eq!(bindings.get("player"), Some(&Parameter::Player));
    }

    #[test]
    fn captured_binding_remains_live() {
        let mut symbols = Symbols::new();
        let mut functions = Functions::new();

        symbols
            .declare_local("amount", Value::integer(100))
            .unwrap();

        let handle = functions
            .register(&[], &[], symbols.capture_visible())
            .unwrap();

        symbols.assign("amount", Value::integer(500)).unwrap();

        let callback = functions
            .resolve_callback(handle, CallbackKind::Operation)
            .unwrap();

        let values = callback.captured_values(&symbols).unwrap();

        assert_eq!(values["amount"].as_integer().unwrap(), 500);
    }

    #[test]
    fn value_callback_requires_effect_specific_abi() {
        let mut functions = Functions::new();

        let handle = functions
            .register(&["e".into(), "c".into()], &[], Captures::default())
            .unwrap();

        let callback = functions
            .resolve_callback(handle, CallbackKind::Value)
            .unwrap();

        assert!(callback.arguments().is_err());
    }
}

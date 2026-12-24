//! Lexical scopes and shared symbolic variable bindings.
//!
//! Bindings have stable identities so closures can capture
//! variables by reference rather than by value.

use super::values::{BindingHandle, CompileResult, Value};

use std::collections::BTreeMap;

// ---------------------------------------------------------
// Limits
// ---------------------------------------------------------

const MAX_SCOPES: usize = 128;
const MAX_BINDINGS: usize = 65_536;

// ---------------------------------------------------------
// Binding
// ---------------------------------------------------------

#[derive(Clone, Debug)]
struct Binding {
    name: String,
    value: Value,
    mutable: bool,
}

// ---------------------------------------------------------
// Lexical scope
// ---------------------------------------------------------

#[derive(Clone, Debug, Default)]
struct Scope {
    names: BTreeMap<String, BindingHandle>,
}

// ---------------------------------------------------------
// Closure captures
// ---------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Captures {
    bindings: BTreeMap<String, BindingHandle>,
}

impl Captures {
    pub(crate) fn get(&self, name: &str) -> Option<BindingHandle> {
        self.bindings.get(name).copied()
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.bindings.contains_key(name)
    }

    pub(crate) fn len(&self) -> usize {
        self.bindings.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.bindings.is_empty()
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, BindingHandle)> {
        self.bindings
            .iter()
            .map(|(name, handle)| (name.as_str(), *handle))
    }
}

// ---------------------------------------------------------
// Function frame
// ---------------------------------------------------------

#[derive(Clone, Debug)]
struct Frame {
    scopes: Vec<Scope>,
    captures: Captures,
}

impl Frame {
    fn new(captures: Captures) -> Self {
        Self {
            scopes: vec![Scope::default()],
            captures,
        }
    }

    fn resolve(&self, name: &str) -> Option<BindingHandle> {
        for scope in self.scopes.iter().rev() {
            if let Some(handle) = scope.names.get(name) {
                return Some(*handle);
            }
        }

        self.captures.get(name)
    }
}

// ---------------------------------------------------------
// Symbol table
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct Symbols {
    bindings: Vec<Binding>,
    globals: BTreeMap<String, BindingHandle>,
    frames: Vec<Frame>,
}

impl Default for Symbols {
    fn default() -> Self {
        Self::new()
    }
}

impl Symbols {
    pub(crate) fn new() -> Self {
        Self {
            bindings: Vec::new(),
            globals: BTreeMap::new(),
            frames: vec![Frame::new(Captures::default())],
        }
    }

    // -----------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------

    fn current_frame(&self) -> &Frame {
        self.frames
            .last()
            .expect("symbol table must contain a root frame")
    }

    fn current_frame_mut(&mut self) -> &mut Frame {
        self.frames
            .last_mut()
            .expect("symbol table must contain a root frame")
    }

    fn validate_name(name: &str) -> CompileResult<()> {
        let mut bytes = name.bytes();

        let Some(first) = bytes.next() else {
            return Err("empty binding name".into());
        };

        if !(first.is_ascii_alphabetic() || first == b'_') {
            return Err(format!("invalid binding name: {name}"));
        }

        if !bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            return Err(format!("invalid binding name: {name}"));
        }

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
        ) {
            return Err(format!("reserved Lua keyword: {name}"));
        }

        Ok(())
    }

    fn allocate(
        &mut self,
        name: String,
        value: Value,
        mutable: bool,
    ) -> CompileResult<BindingHandle> {
        if self.bindings.len() >= MAX_BINDINGS {
            return Err("symbol binding budget exceeded".into());
        }

        let index = u32::try_from(self.bindings.len()).map_err(|_| "binding handle overflow")?;

        self.bindings.push(Binding {
            name,
            value,
            mutable,
        });

        Ok(BindingHandle(index))
    }

    fn binding(&self, handle: BindingHandle) -> CompileResult<&Binding> {
        self.bindings
            .get(handle.0 as usize)
            .ok_or_else(|| format!("invalid binding handle: {}", handle.0))
    }

    fn binding_mut(&mut self, handle: BindingHandle) -> CompileResult<&mut Binding> {
        self.bindings
            .get_mut(handle.0 as usize)
            .ok_or_else(|| format!("invalid binding handle: {}", handle.0))
    }

    // -----------------------------------------------------
    // Scope management
    // -----------------------------------------------------

    pub(crate) fn enter_scope(&mut self) -> CompileResult<()> {
        let frame = self.current_frame_mut();

        if frame.scopes.len() >= MAX_SCOPES {
            return Err("lexical scope budget exceeded".into());
        }

        frame.scopes.push(Scope::default());

        Ok(())
    }

    pub(crate) fn leave_scope(&mut self) -> CompileResult<()> {
        let frame = self.current_frame_mut();

        if frame.scopes.len() <= 1 {
            return Err("cannot remove root lexical scope".into());
        }

        frame.scopes.pop();

        // Bindings remain allocated because closures may
        // still reference them.

        Ok(())
    }

    pub(crate) fn scope_depth(&self) -> usize {
        self.current_frame().scopes.len()
    }

    pub(crate) fn frame_depth(&self) -> usize {
        self.frames.len()
    }

    pub(crate) fn binding_count(&self) -> usize {
        self.bindings.len()
    }

    // -----------------------------------------------------
    // Local declarations
    // -----------------------------------------------------

    pub(crate) fn declare_local(
        &mut self,
        name: impl Into<String>,
        value: Value,
    ) -> CompileResult<BindingHandle> {
        self.declare(name.into(), value, true)
    }

    pub(crate) fn declare_constant(
        &mut self,
        name: impl Into<String>,
        value: Value,
    ) -> CompileResult<BindingHandle> {
        self.declare(name.into(), value, false)
    }

    fn declare(
        &mut self,
        name: String,
        value: Value,
        mutable: bool,
    ) -> CompileResult<BindingHandle> {
        Self::validate_name(&name)?;

        let handle = self.allocate(name.clone(), value, mutable)?;

        let scope = self
            .current_frame_mut()
            .scopes
            .last_mut()
            .expect("missing lexical scope");

        // A new local may shadow an existing local,
        // including one declared in the same block.
        // The previous binding remains valid for closures.

        scope.names.insert(name, handle);

        Ok(handle)
    }

    // -----------------------------------------------------
    // Global declarations
    // -----------------------------------------------------

    pub(crate) fn define_global(
        &mut self,
        name: impl Into<String>,
        value: Value,
    ) -> CompileResult<BindingHandle> {
        self.define_global_inner(name.into(), value, true)
    }

    pub(crate) fn define_global_constant(
        &mut self,
        name: impl Into<String>,
        value: Value,
    ) -> CompileResult<BindingHandle> {
        self.define_global_inner(name.into(), value, false)
    }

    fn define_global_inner(
        &mut self,
        name: String,
        value: Value,
        mutable: bool,
    ) -> CompileResult<BindingHandle> {
        Self::validate_name(&name)?;

        if self.globals.contains_key(&name) {
            return Err(format!("global binding already defined: {name}"));
        }

        let handle = self.allocate(name.clone(), value, mutable)?;

        self.globals.insert(name, handle);

        Ok(handle)
    }

    // -----------------------------------------------------
    // Name resolution
    // -----------------------------------------------------

    pub(crate) fn resolve(&self, name: &str) -> Option<BindingHandle> {
        self.current_frame()
            .resolve(name)
            .or_else(|| self.globals.get(name).copied())
    }

    pub(crate) fn resolve_local(&self, name: &str) -> Option<BindingHandle> {
        self.current_frame().resolve(name)
    }

    pub(crate) fn resolve_global(&self, name: &str) -> Option<BindingHandle> {
        self.globals.get(name).copied()
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.resolve(name).is_some()
    }

    pub(crate) fn contains_current_scope(&self, name: &str) -> bool {
        self.current_frame()
            .scopes
            .last()
            .is_some_and(|scope| scope.names.contains_key(name))
    }

    // -----------------------------------------------------
    // Reading values
    // -----------------------------------------------------

    pub(crate) fn get(&self, name: &str) -> CompileResult<&Value> {
        let handle = self
            .resolve(name)
            .ok_or_else(|| format!("unresolved symbol: {name}"))?;

        self.read(handle)
    }

    pub(crate) fn get_cloned(&self, name: &str) -> CompileResult<Value> {
        self.get(name).cloned()
    }

    pub(crate) fn read(&self, handle: BindingHandle) -> CompileResult<&Value> {
        Ok(&self.binding(handle)?.value)
    }

    pub(crate) fn read_cloned(&self, handle: BindingHandle) -> CompileResult<Value> {
        self.read(handle).cloned()
    }

    // -----------------------------------------------------
    // Assignment
    // -----------------------------------------------------

    pub(crate) fn assign(&mut self, name: &str, value: Value) -> CompileResult<()> {
        let handle = self
            .resolve(name)
            .ok_or_else(|| format!("assignment to unresolved symbol: {name}"))?;

        self.write(handle, value)
    }

    /// Explicit Lua global assignment.
    ///
    /// Unknown global creation must be authorized by
    /// the interpreter rather than silently inferred.

    pub(crate) fn assign_global(
        &mut self,
        name: &str,
        value: Value,
        allow_create: bool,
    ) -> CompileResult<()> {
        if let Some(handle) = self.resolve_global(name) {
            return self.write(handle, value);
        }

        if !allow_create {
            return Err(format!("assignment to unknown global: {name}"));
        }

        self.define_global(name, value)?;

        Ok(())
    }

    pub(crate) fn write(&mut self, handle: BindingHandle, value: Value) -> CompileResult<()> {
        let binding = self.binding_mut(handle)?;

        if !binding.mutable {
            return Err(format!("assignment to immutable binding: {}", binding.name));
        }

        binding.value = value;

        Ok(())
    }

    pub(crate) fn is_mutable(&self, handle: BindingHandle) -> CompileResult<bool> {
        Ok(self.binding(handle)?.mutable)
    }

    // -----------------------------------------------------
    // Parallel local declarations
    // -----------------------------------------------------

    /// RHS expressions must already have been evaluated
    /// in the original environment before calling this.

    pub(crate) fn declare_many(
        &mut self,
        names: &[String],
        values: Vec<Value>,
    ) -> CompileResult<Vec<BindingHandle>> {
        for name in names {
            Self::validate_name(name)?;
        }

        if names.len() > MAX_BINDINGS.saturating_sub(self.bindings.len()) {
            return Err("symbol binding budget exceeded".into());
        }

        let values = super::values::assignment_values(values, names.len());

        let mut handles = Vec::with_capacity(names.len());

        for (name, value) in names.iter().zip(values) {
            handles.push(self.declare_local(name.clone(), value)?);
        }

        Ok(handles)
    }

    // -----------------------------------------------------
    // Parallel assignment
    // -----------------------------------------------------

    pub(crate) fn assign_many(
        &mut self,
        names: &[String],
        values: Vec<Value>,
    ) -> CompileResult<()> {
        let handles = names
            .iter()
            .map(|name| {
                self.resolve(name)
                    .ok_or_else(|| format!("unresolved assignment: {name}"))
            })
            .collect::<CompileResult<Vec<_>>>()?;

        self.write_many(&handles, values)
    }

    pub(crate) fn write_many(
        &mut self,
        handles: &[BindingHandle],
        values: Vec<Value>,
    ) -> CompileResult<()> {
        // Validate all destinations before changing state.

        for handle in handles {
            if !self.is_mutable(*handle)? {
                return Err(format!("immutable assignment destination: {}", handle.0));
            }
        }

        let values = super::values::assignment_values(values, handles.len());

        for (handle, value) in handles.iter().zip(values) {
            self.write(*handle, value)?;
        }

        Ok(())
    }

    // -----------------------------------------------------
    // Closure capture
    // -----------------------------------------------------

    /// Capture visible lexical bindings.
    ///
    /// Globals are resolved dynamically and are not
    /// included in the lexical capture set.

    pub(crate) fn capture_visible(&self) -> Captures {
        let frame = self.current_frame();

        let mut bindings = frame.captures.bindings.clone();

        for scope in &frame.scopes {
            for (name, handle) in &scope.names {
                bindings.insert(name.clone(), *handle);
            }
        }

        Captures { bindings }
    }

    /// Capture only explicitly requested lexical names.

    pub(crate) fn capture_names(&self, names: &[String]) -> CompileResult<Captures> {
        let mut bindings = BTreeMap::new();

        for name in names {
            if let Some(handle) = self.resolve_local(name) {
                bindings.insert(name.clone(), handle);
            } else if self.resolve_global(name).is_none() {
                return Err(format!("unresolved closure capture: {name}"));
            }
        }

        Ok(Captures { bindings })
    }

    // -----------------------------------------------------
    // Function frames
    // -----------------------------------------------------

    pub(crate) fn enter_function(&mut self, captures: Captures) -> CompileResult<()> {
        if self.frames.len() >= MAX_SCOPES {
            return Err("function frame budget exceeded".into());
        }

        for (_, handle) in captures.iter() {
            self.binding(handle)?;
        }

        // A function receives its own lexical environment.
        // It cannot see the caller's locals unless those
        // bindings were captured when it was defined.

        self.frames.push(Frame::new(captures));

        Ok(())
    }

    pub(crate) fn leave_function(&mut self) -> CompileResult<()> {
        if self.frames.len() <= 1 {
            return Err("cannot remove root function frame".into());
        }

        self.frames.pop();

        Ok(())
    }

    // -----------------------------------------------------
    // Controlled scope execution
    // -----------------------------------------------------

    pub(crate) fn with_scope<T>(
        &mut self,
        operation: impl FnOnce(&mut Self) -> CompileResult<T>,
    ) -> CompileResult<T> {
        self.enter_scope()?;

        let result = operation(self);
        let cleanup = self.leave_scope();

        match (result, cleanup) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), _) => Err(error),
            (_, Err(error)) => Err(error),
        }
    }

    pub(crate) fn with_function<T>(
        &mut self,
        captures: Captures,
        operation: impl FnOnce(&mut Self) -> CompileResult<T>,
    ) -> CompileResult<T> {
        self.enter_function(captures)?;

        let result = operation(self);
        let cleanup = self.leave_function();

        match (result, cleanup) {
            (Ok(value), Ok(())) => Ok(value),
            (Err(error), _) => Err(error),
            (_, Err(error)) => Err(error),
        }
    }
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexical_shadowing() {
        let mut symbols = Symbols::new();

        symbols.declare_local("x", Value::integer(10)).unwrap();

        symbols.enter_scope().unwrap();

        symbols.declare_local("x", Value::integer(20)).unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 20);

        symbols.leave_scope().unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 10);
    }

    #[test]
    fn closure_preserves_binding_identity() {
        let mut symbols = Symbols::new();

        symbols.declare_local("x", Value::integer(10)).unwrap();

        let captures = symbols.capture_visible();

        symbols.assign("x", Value::integer(25)).unwrap();

        symbols.enter_function(captures).unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 25);

        symbols.assign("x", Value::integer(50)).unwrap();

        symbols.leave_function().unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 50);
    }

    #[test]
    fn closure_survives_scope_exit() {
        let mut symbols = Symbols::new();

        symbols.enter_scope().unwrap();

        symbols.declare_local("x", Value::integer(42)).unwrap();

        let captures = symbols.capture_visible();

        symbols.leave_scope().unwrap();

        assert!(symbols.get("x").is_err());

        symbols.enter_function(captures).unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 42);

        symbols.leave_function().unwrap();
    }

    #[test]
    fn caller_locals_are_not_visible() {
        let mut symbols = Symbols::new();

        let captures = symbols.capture_visible();

        symbols
            .declare_local("caller_only", Value::integer(1))
            .unwrap();

        symbols.enter_function(captures).unwrap();

        assert!(symbols.get("caller_only").is_err());

        symbols.leave_function().unwrap();
    }

    #[test]
    fn parallel_assignment() {
        let mut symbols = Symbols::new();

        symbols.declare_local("a", Value::integer(1)).unwrap();

        symbols.declare_local("b", Value::integer(2)).unwrap();

        let values = vec![
            symbols.get_cloned("b").unwrap(),
            symbols.get_cloned("a").unwrap(),
        ];

        symbols
            .assign_many(&["a".into(), "b".into()], values)
            .unwrap();

        assert_eq!(symbols.get("a").unwrap().as_integer().unwrap(), 2);

        assert_eq!(symbols.get("b").unwrap().as_integer().unwrap(), 1);
    }

    #[test]
    fn immutable_bindings_are_protected() {
        let mut symbols = Symbols::new();

        symbols
            .define_global_constant("REASON_EFFECT", Value::named("REASON_EFFECT"))
            .unwrap();

        assert!(symbols.assign("REASON_EFFECT", Value::integer(0)).is_err());
    }

    #[test]
    fn redeclaration_preserves_old_capture() {
        let mut symbols = Symbols::new();

        symbols.declare_local("x", Value::integer(1)).unwrap();

        let captures = symbols.capture_visible();

        symbols.declare_local("x", Value::integer(2)).unwrap();

        symbols.enter_function(captures).unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 1);

        symbols.leave_function().unwrap();

        assert_eq!(symbols.get("x").unwrap().as_integer().unwrap(), 2);
    }
}

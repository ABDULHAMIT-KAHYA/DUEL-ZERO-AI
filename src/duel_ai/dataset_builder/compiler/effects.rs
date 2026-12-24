//! Effect object identities, cloning and registration.
//!
//! Tracks effect lifecycle, declarative properties,
//! callback identities and registration order.
//!
//! Unsupported mutations are rejected rather than ignored.

use super::{
    callbacks::{Callback, Functions},
    values::{CompileResult, EffectHandle, FunctionHandle, Value},
};

use std::collections::{BTreeMap, BTreeSet};

const MAX_EFFECTS: usize = 128;

pub(crate) type SymbolicProperties = BTreeMap<String, Vec<Value>>;

// ---------------------------------------------------------
// Effect object
// ---------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct EffectObject {
    pub(crate) source: Value,
    pub(crate) properties: SymbolicProperties,
    pub(crate) registered: bool,

    written: BTreeSet<String>,
    cloned_from: Option<EffectHandle>,
    registration_index: Option<usize>,
}

impl EffectObject {
    pub(crate) fn property(&self, name: &str) -> Option<&[Value]> {
        self.properties.get(name).map(Vec::as_slice)
    }

    pub(crate) fn has_property(&self, name: &str) -> bool {
        self.properties.contains_key(name)
    }

    pub(crate) fn require_property(&self, name: &str) -> CompileResult<&[Value]> {
        self.property(name)
            .ok_or_else(|| format!("missing effect property: {name}"))
    }

    pub(crate) fn single_property(&self, name: &str) -> CompileResult<Option<&Value>> {
        match self.property(name) {
            None => Ok(None),

            Some([value]) => Ok(Some(value)),

            Some(_) => Err(format!("expected one value for {name}")),
        }
    }

    pub(crate) fn require_single(&self, name: &str) -> CompileResult<&Value> {
        self.single_property(name)?
            .ok_or_else(|| format!("missing effect property: {name}"))
    }

    pub(crate) fn callback_handle(&self, setter: &str) -> CompileResult<Option<FunctionHandle>> {
        match self.single_property(setter)? {
            None => Ok(None),

            Some(value) if value.is_nil() => Ok(None),

            Some(value) => Ok(Some(value.as_function()?)),
        }
    }

    pub(crate) fn resolve_callback(
        &self,
        setter: &str,
        functions: &Functions,
    ) -> CompileResult<Option<Callback>> {
        match self.single_property(setter)? {
            None => Ok(None),

            Some(value) if value.is_nil() => Ok(None),

            Some(value) => Ok(Some(functions.resolve_setter(setter, value)?)),
        }
    }

    pub(crate) fn cloned_from(&self) -> Option<EffectHandle> {
        self.cloned_from
    }

    pub(crate) fn registration_index(&self) -> Option<usize> {
        self.registration_index
    }

    pub(crate) fn property_names(&self) -> impl Iterator<Item = &str> {
        self.properties.keys().map(String::as_str)
    }

    /// Lowering must explicitly account for every
    /// property that can affect gameplay.
    pub(crate) fn require_supported_properties(&self, supported: &[&str]) -> CompileResult<()> {
        for name in self.properties.keys() {
            if !supported.contains(&name.as_str()) {
                return Err(format!("unsupported effect property: {name}"));
            }
        }

        Ok(())
    }
}

// ---------------------------------------------------------
// Registered effect
// ---------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub(crate) struct RegisteredEffect<'a> {
    pub(crate) handle: EffectHandle,
    pub(crate) index: usize,
    pub(crate) object: &'a EffectObject,
}

// ---------------------------------------------------------
// Effect registry
// ---------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub(crate) struct Effects {
    objects: Vec<EffectObject>,
    order: Vec<EffectHandle>,
}

impl Effects {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    // -----------------------------------------------------
    // Allocation
    // -----------------------------------------------------

    fn allocate(&mut self, object: EffectObject) -> CompileResult<EffectHandle> {
        if self.objects.len() >= MAX_EFFECTS {
            return Err("effect object budget exceeded".into());
        }

        let handle = EffectHandle(self.objects.len() as u32);

        self.objects.push(object);

        Ok(handle)
    }

    pub(crate) fn create(&mut self, source: Value) -> CompileResult<EffectHandle> {
        source.as_cards()?;

        self.allocate(EffectObject {
            source,
            properties: BTreeMap::new(),
            registered: false,

            written: BTreeSet::new(),
            cloned_from: None,
            registration_index: None,
        })
    }

    // -----------------------------------------------------
    // Object access
    // -----------------------------------------------------

    pub(crate) fn get(&self, handle: EffectHandle) -> CompileResult<&EffectObject> {
        self.objects
            .get(handle.0 as usize)
            .ok_or_else(|| format!("unknown effect object: {}", handle.0))
    }

    fn get_mut(&mut self, handle: EffectHandle) -> CompileResult<&mut EffectObject> {
        self.objects
            .get_mut(handle.0 as usize)
            .ok_or_else(|| format!("unknown effect object: {}", handle.0))
    }

    pub(crate) fn source(&self, handle: EffectHandle) -> CompileResult<Value> {
        Ok(self.get(handle)?.source.clone())
    }

    pub(crate) fn is_registered(&self, handle: EffectHandle) -> CompileResult<bool> {
        Ok(self.get(handle)?.registered)
    }

    // -----------------------------------------------------
    // Cloning
    // -----------------------------------------------------

    pub(crate) fn clone_effect(&mut self, handle: EffectHandle) -> CompileResult<EffectHandle> {
        let mut object = self.get(handle)?.clone();

        // Clone the current properties, but create a new
        // effect identity and registration lifecycle.

        object.registered = false;
        object.registration_index = None;
        object.cloned_from = Some(handle);

        // Inherited setters may be overridden once on
        // the new effect object.
        object.written.clear();

        self.allocate(object)
    }

    // -----------------------------------------------------
    // Property mutation
    // -----------------------------------------------------

    pub(crate) fn set(
        &mut self,
        handle: EffectHandle,
        name: &str,
        arguments: Vec<Value>,
    ) -> CompileResult<()> {
        validate_setter(name, &arguments)?;

        let object = self.get_mut(handle)?;

        if object.registered {
            return Err("post-registration effect mutation unsupported".into());
        }

        // Do not assume repeated setters have replacement
        // semantics. Some engine setters can accumulate
        // state or have additional side effects.

        if object.written.contains(name) {
            return Err(format!("repeated effect setter unsupported: {name}"));
        }

        object.written.insert(name.to_string());

        object.properties.insert(name.to_string(), arguments);

        Ok(())
    }

    // -----------------------------------------------------
    // Registration
    // -----------------------------------------------------

    pub(crate) fn register(&mut self, handle: EffectHandle, receiver: &Value) -> CompileResult<()> {
        let index = self.order.len();

        let object = self.get_mut(handle)?;

        if object.registered {
            return Err("duplicate effect registration".into());
        }

        if &object.source != receiver {
            return Err("effect registration owner mismatch".into());
        }

        object.require_single("SetType")?;

        object.registered = true;
        object.registration_index = Some(index);

        self.order.push(handle);

        Ok(())
    }

    // -----------------------------------------------------
    // Lifecycle validation
    // -----------------------------------------------------

    pub(crate) fn validate_complete(&self) -> CompileResult<()> {
        if self.order.is_empty() {
            return Err("no registered effects".into());
        }

        if self.order.len() != self.objects.len() {
            return Err(format!(
                "incomplete effect initialization: \
                 {} created, {} registered",
                self.objects.len(),
                self.order.len()
            ));
        }

        let mut seen = BTreeSet::new();

        for (index, handle) in self.order.iter().enumerate() {
            if !seen.insert(*handle) {
                return Err("duplicate effect registration identity".into());
            }

            let object = self.get(*handle)?;

            if !object.registered {
                return Err("unregistered effect in registration order".into());
            }

            if object.registration_index != Some(index) {
                return Err("effect registration index mismatch".into());
            }

            object.require_single("SetType")?;
        }

        Ok(())
    }

    // -----------------------------------------------------
    // Registered effect access
    // -----------------------------------------------------

    pub(crate) fn registered(&self) -> CompileResult<Vec<&EffectObject>> {
        self.validate_complete()?;

        self.order.iter().map(|handle| self.get(*handle)).collect()
    }

    pub(crate) fn registered_effects(&self) -> CompileResult<Vec<RegisteredEffect<'_>>> {
        self.validate_complete()?;

        self.order
            .iter()
            .enumerate()
            .map(|(index, handle)| {
                Ok(RegisteredEffect {
                    handle: *handle,
                    index,
                    object: self.get(*handle)?,
                })
            })
            .collect()
    }

    pub(crate) fn registered_handles(&self) -> CompileResult<&[EffectHandle]> {
        self.validate_complete()?;

        Ok(&self.order)
    }

    pub(crate) fn registered_count(&self) -> usize {
        self.order.len()
    }

    pub(crate) fn object_count(&self) -> usize {
        self.objects.len()
    }
}

// ---------------------------------------------------------
// Setter validation
// ---------------------------------------------------------

fn validate_setter(name: &str, arguments: &[Value]) -> CompileResult<()> {
    let valid_arity = match name {
        "SetType" | "SetCode" | "SetRange" | "SetProperty" | "SetCategory" | "SetDescription"
        | "SetCondition" | "SetCost" | "SetTarget" | "SetOperation" | "SetValue"
        | "SetLabelObject" => arguments.len() == 1,

        "SetTargetRange" => arguments.len() == 2,

        "SetCountLimit" => {
            matches!(arguments.len(), 1..=3)
        }

        "SetReset" | "SetHintTiming" => {
            matches!(arguments.len(), 1..=2)
        }

        "SetLabel" => {
            matches!(arguments.len(), 1..=8)
        }

        _ => {
            return Err(format!("unknown effect setter: {name}"));
        }
    };

    if !valid_arity {
        return Err(format!(
            "invalid argument count for {name}: {}",
            arguments.len()
        ));
    }

    match name {
        "SetCondition" | "SetCost" | "SetTarget" | "SetOperation" => {
            if !arguments[0].is_nil() {
                arguments[0].as_function()?;
            }
        }

        // SetValue can be a constant or callback.
        // Its meaning depends on the effect code and
        // must be checked during lowering.
        "SetValue" => {
            if !arguments[0].is_constant() && arguments[0].as_function().is_err() {
                return Err("unsupported effect value".into());
            }
        }

        _ => {}
    }

    Ok(())
}

// ---------------------------------------------------------
// Inline tests
// ---------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use crate::duel_effect::Cards;

    fn source() -> Value {
        Value::Cards(Cards::Source)
    }

    fn create_effect(effects: &mut Effects) -> EffectHandle {
        let handle = effects.create(source()).unwrap();

        effects
            .set(handle, "SetType", vec![Value::named("EFFECT_TYPE_SINGLE")])
            .unwrap();

        handle
    }

    #[test]
    fn clone_has_independent_properties() {
        let mut effects = Effects::new();

        let original = create_effect(&mut effects);

        effects
            .set(original, "SetValue", vec![Value::integer(500)])
            .unwrap();

        let cloned = effects.clone_effect(original).unwrap();

        effects
            .set(cloned, "SetValue", vec![Value::integer(1000)])
            .unwrap();

        assert_eq!(
            effects
                .get(original)
                .unwrap()
                .require_single("SetValue")
                .unwrap()
                .as_integer()
                .unwrap(),
            500
        );

        assert_eq!(
            effects
                .get(cloned)
                .unwrap()
                .require_single("SetValue")
                .unwrap()
                .as_integer()
                .unwrap(),
            1000
        );

        assert_eq!(effects.get(cloned).unwrap().cloned_from(), Some(original));
    }

    #[test]
    fn registration_order_is_preserved() {
        let mut effects = Effects::new();

        let first = create_effect(&mut effects);
        let second = create_effect(&mut effects);

        effects.register(second, &source()).unwrap();
        effects.register(first, &source()).unwrap();

        let registered = effects.registered_effects().unwrap();

        assert_eq!(registered[0].handle, second);
        assert_eq!(registered[1].handle, first);

        assert_eq!(registered[0].index, 0);
        assert_eq!(registered[1].index, 1);
    }

    #[test]
    fn incomplete_initialization_is_rejected() {
        let mut effects = Effects::new();

        let first = create_effect(&mut effects);

        create_effect(&mut effects);

        effects.register(first, &source()).unwrap();

        assert!(effects.validate_complete().is_err());
    }

    #[test]
    fn repeated_setter_is_rejected() {
        let mut effects = Effects::new();

        let handle = create_effect(&mut effects);

        assert!(effects
            .set(handle, "SetType", vec![Value::named("EFFECT_TYPE_FIELD")],)
            .is_err());
    }

    #[test]
    fn registered_effect_cannot_be_mutated() {
        let mut effects = Effects::new();

        let handle = create_effect(&mut effects);

        effects.register(handle, &source()).unwrap();

        assert!(effects
            .set(handle, "SetValue", vec![Value::integer(500)],)
            .is_err());
    }
}

use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub struct AdamWConfig {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,
    pub weight_decay: f32,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            learning_rate: 0.001,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
            weight_decay: 0.01,
        }
    }
}

pub struct AdamW {
    pub config: AdamWConfig,
    pub first_moment: Vec<f32>,
    pub second_moment: Vec<f32>,
    pub step: u64,
}

impl AdamW {
    pub fn new(parameter_count: usize, config: AdamWConfig) -> Self {
        Self {
            config,
            first_moment: vec![0.0; parameter_count],
            second_moment: vec![0.0; parameter_count],
            step: 0,
        }
    }

    pub fn update(&mut self, parameters: &mut [f32], gradients: &[f32]) -> Result<(), String> {
        if parameters.len() != gradients.len()
            || parameters.len() != self.first_moment.len()
            || parameters.len() != self.second_moment.len()
        {
            return Err("Optimizer dimensions mismatch".into());
        }

        if gradients.iter().any(|g| !g.is_finite()) || parameters.iter().any(|p| !p.is_finite()) {
            return Err("Non-finite parameters or gradients".into());
        }

        let config = self.config;

        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || !(0.0..1.0).contains(&config.beta1)
            || !(0.0..1.0).contains(&config.beta2)
            || !config.epsilon.is_finite()
            || config.epsilon <= 0.0
            || !config.weight_decay.is_finite()
            || config.weight_decay < 0.0
        {
            return Err("Invalid optimizer configuration".into());
        }

        self.step = self.step.checked_add(1).ok_or("Optimizer step overflow")?;

        let correction1 = 1.0 - config.beta1.powf(self.step as f32);

        let correction2 = 1.0 - config.beta2.powf(self.step as f32);

        parameters
            .par_iter_mut()
            .zip(gradients.par_iter())
            .zip(self.first_moment.par_iter_mut())
            .zip(self.second_moment.par_iter_mut())
            .for_each(|(((parameter, &gradient), m), v)| {
                *m = config.beta1 * *m + (1.0 - config.beta1) * gradient;

                *v = config.beta2 * *v + (1.0 - config.beta2) * gradient * gradient;

                let m_hat = *m / correction1;
                let v_hat = *v / correction2;

                let adaptive = m_hat / (v_hat.sqrt() + config.epsilon);

                let decay = config.weight_decay * *parameter;

                *parameter -= config.learning_rate * (adaptive + decay);
            });

        Ok(())
    }
}

pub fn gradient_norm(gradients: &[f32]) -> f64 {
    gradients
        .par_iter()
        .map(|&g| {
            let value = g as f64;
            value * value
        })
        .sum::<f64>()
        .sqrt()
}

pub fn clip_gradients(gradients: &mut [f32], max_norm: f32) -> Result<f64, String> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err("Invalid maximum gradient norm".into());
    }

    let norm = gradient_norm(gradients);

    if !norm.is_finite() {
        return Err("Non-finite gradient norm".into());
    }

    if norm > max_norm as f64 {
        let scale = (max_norm as f64 / norm) as f32;

        gradients.par_iter_mut().for_each(|g| *g *= scale);
    }

    Ok(norm)
}

pub fn sgd(parameters: &mut [f32], gradients: &[f32], learning_rate: f32) -> Result<(), String> {
    if parameters.len() != gradients.len() {
        return Err("SGD dimensions mismatch".into());
    }

    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err("Invalid learning rate".into());
    }

    if gradients.iter().any(|g| !g.is_finite()) || parameters.iter().any(|p| !p.is_finite()) {
        return Err("Non-finite parameters or gradients".into());
    }

    parameters
        .par_iter_mut()
        .zip(gradients.par_iter())
        .for_each(|(parameter, &gradient)| {
            *parameter -= learning_rate * gradient;
        });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimizer_reduces_loss() {
        let mut parameters = vec![5.0, -5.0];

        let mut optimizer = AdamW::new(
            parameters.len(),
            AdamWConfig {
                learning_rate: 0.1,
                weight_decay: 0.0,
                ..Default::default()
            },
        );

        let initial_loss: f32 = parameters.iter().map(|x| x * x).sum();

        for _ in 0..100 {
            let gradients: Vec<f32> = parameters.iter().map(|&x| 2.0 * x).collect();

            optimizer.update(&mut parameters, &gradients).unwrap();
        }

        let final_loss: f32 = parameters.iter().map(|x| x * x).sum();

        assert!(final_loss < initial_loss * 0.01);
    }
}

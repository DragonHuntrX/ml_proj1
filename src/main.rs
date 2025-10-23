use burn::{
    backend::{self, Autodiff},
    data::dataset::vision,
    optim::AdamConfig,
    tensor::Device,
};

use crate::{model::ModelConfig, train::TrainingConfig};

mod dataset;
mod model;
mod train;

type MyB = backend::Cuda;
type MyADB = Autodiff<MyB>;

fn main() {
    let device = Device::<MyADB>::default();

    let model = ModelConfig::new().with_alpha(1.);
    let optim = AdamConfig::new();
    let config = TrainingConfig::new(model, optim)
        .with_batch_size(16)
        .with_num_epochs(250)
        .with_num_workers(4);
    train::train::<MyADB>("artifacts", config, device);
}

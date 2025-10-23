use std::sync::Arc;

use burn::{
    config::Config,
    data::{
        dataloader::{DataLoader, DataLoaderBuilder},
        dataset::{
            transform::{PartialDataset, ShuffledDataset},
            vision::ImageFolderDataset,
            Dataset,
        },
    },
    module::Module,
    optim::AdamConfig,
    record::CompactRecorder,
    tensor::{backend::AutodiffBackend, Device},
    train::{
        metric::{AccuracyMetric, LossMetric},
        LearnerBuilder,
    },
};
use rand::{rngs::StdRng, SeedableRng};

use crate::{
    dataset::{SkinImageBatch, SkinImageBatcher},
    model::ModelConfig,
};

const TEST_PERCENT: f32 = 0.05;

#[derive(Config)]
pub struct TrainingConfig {
    pub model: ModelConfig,
    pub optimizer: AdamConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 4)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
}

fn create_artifact_dir(artifact_dir: &str) {
    // Remove existing artifacts before to get an accurate learner summary
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

pub fn train<AdB: AutodiffBackend>(
    artifact_dir: &str,
    config: TrainingConfig,
    device: Device<AdB>,
) {
    create_artifact_dir(artifact_dir);
    config
        .save(format!("{artifact_dir}/config.json"))
        .expect("Config file should be saved successfully.");

    AdB::seed(config.seed);

    let (dataloader_train, dataloader_test) = get_dataloaders::<AdB>("out", config.batch_size);

    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .devices(vec![device.clone()])
        .num_epochs(config.num_epochs)
        .summary()
        .build(
            config.model.init(&device),
            config.optimizer.init(),
            config.learning_rate,
        );

    let model_trained = learner.fit(dataloader_train, dataloader_test);

    model_trained
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}

pub fn get_dataloaders<AdB: AutodiffBackend>(
    root: &str,
    batch_size: usize,
) -> (
    Arc<dyn DataLoader<AdB, SkinImageBatch<AdB>>>,
    Arc<dyn DataLoader<AdB::InnerBackend, SkinImageBatch<AdB::InnerBackend>>>,
) {
    let dataset = ImageFolderDataset::new_classification(root).unwrap();

    let mut rng = StdRng::seed_from_u64(42);
    let shuffled_ds = ShuffledDataset::new(dataset, &mut rng);

    let n = shuffled_ds.len();
    let n_train = (n as f32 * (1. - TEST_PERCENT)).round() as usize;

    let shared = Arc::new(shuffled_ds);

    let train_ds = PartialDataset::new(shared.clone(), 0, n_train);
    let test_ds = PartialDataset::new(shared, n_train, n);

    let train_loader = DataLoaderBuilder::new(SkinImageBatcher::default())
        .batch_size(batch_size)
        .build(train_ds);

    let test_loader = DataLoaderBuilder::new(SkinImageBatcher::default())
        .batch_size(batch_size)
        .build(test_ds);

    (train_loader, test_loader)
}

// pub struct Model {
//     conv1:
// }
//

use burn::{
    config::Config,
    module::Module,
    nn::{
        self,
        conv::{Conv2d, Conv2dConfig},
        loss::CrossEntropyLossConfig,
        pool::{AdaptiveAvgPool2d, AdaptiveAvgPool2dConfig, MaxPool2d},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, Relu,
    },
    prelude::Backend,
    tensor::{backend::AutodiffBackend, Device, Int, Tensor},
    train::{ClassificationOutput, TrainOutput, TrainStep, ValidStep},
};

use crate::dataset::SkinImageBatch;

#[derive(Module, Debug)]
pub struct Model<B: Backend> {
    // Block 1
    dw1: Conv2d<B>,
    bn1a: BatchNorm<B, 2>,
    pw1: Conv2d<B>,
    bn1b: BatchNorm<B, 2>,

    dw2: Conv2d<B>,
    bn2a: BatchNorm<B, 2>,
    pw2: Conv2d<B>,
    bn2b: BatchNorm<B, 2>,

    dw3: Conv2d<B>,
    bn3a: BatchNorm<B, 2>,
    pw3: Conv2d<B>,
    bn3b: BatchNorm<B, 2>,

    dw4: Conv2d<B>,
    bn4a: BatchNorm<B, 2>,
    pw4: Conv2d<B>,
    bn4b: BatchNorm<B, 2>,

    fc: Linear<B>,

    gap: AdaptiveAvgPool2d,
    drop: Dropout,
    act: Relu,
}

impl<B: Backend> Model<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        // Block 1
        let x1 = x.clone();
        let x1 = self.act.forward(self.bn1a.forward(self.dw1.forward(x1)));
        let x1 = self.act.forward(self.bn1b.forward(self.pw1.forward(x1)));

        // Block 2

        // let x2 = Tensor::cat(vec![x.clone(), x1.clone()], 1);
        let x2 = x1;
        let x2 = self.act.forward(self.bn2a.forward(self.dw2.forward(x2)));
        let x2 = self.act.forward(self.bn2b.forward(self.pw2.forward(x2)));

        let x3 = x2;
        // let x3 = Tensor::cat(vec![x.clone(), x1.clone(), x2.clone()], 1);
        let x3 = self.act.forward(self.bn3a.forward(self.dw3.forward(x3)));
        let x3 = self.act.forward(self.bn3b.forward(self.pw3.forward(x3)));

        let x4 = x3;
        // let x4 = Tensor::cat(vec![x, x1, x2, x3], 1);
        let x4 = self.act.forward(self.bn4a.forward(self.dw4.forward(x4)));
        let x4 = self.act.forward(self.bn4b.forward(self.pw4.forward(x4)));

        // Global Average Pooling
        let x = self.gap.forward(x4);
        let x = x.flatten(1, 3);

        // Classifier Head
        let x = self.drop.forward(x);
        self.fc.forward(x)
    }
    pub fn forward_classification(
        &self,
        images: Tensor<B, 4>,
        targets: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(images);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), targets.clone());
        ClassificationOutput::new(loss, output, targets)
    }
}

impl<B: AutodiffBackend> TrainStep<SkinImageBatch<B>, ClassificationOutput<B>> for Model<B> {
    fn step(&self, item: SkinImageBatch<B>) -> burn::train::TrainOutput<ClassificationOutput<B>> {
        let item = self.forward_classification(item.images, item.targets);

        TrainOutput::new(self, item.loss.backward(), item)
    }
}

impl<B: Backend> ValidStep<SkinImageBatch<B>, ClassificationOutput<B>> for Model<B> {
    fn step(&self, batch: SkinImageBatch<B>) -> ClassificationOutput<B> {
        self.forward_classification(batch.images, batch.targets)
    }
}

#[derive(Config, Debug)]
pub struct ModelConfig {
    #[config(default = "0.75")]
    alpha: f32,
    #[config(default = "3")]
    in_ch: usize,
    #[config(default = "10")]
    num_classes: usize,
    #[config(default = "0.15")]
    p_drop: f64,
}

impl ModelConfig {
    pub fn init<B: Backend>(&self, device: &Device<B>) -> Model<B> {
        let ch1 = ((32. * self.alpha).round() as usize).max(0);
        let ch2 = ((64. * self.alpha).round() as usize).max(0);
        let ch3 = ((96. * self.alpha).round() as usize).max(0);
        let ch4 = ((128. * self.alpha).round() as usize).max(0);
        Model {
            dw1: Conv2dConfig::new([self.in_ch, self.in_ch], [3, 3])
                .with_stride([2, 2])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1))
                .with_groups(self.in_ch)
                .with_bias(false)
                .init(device),
            bn1a: BatchNormConfig::new(self.in_ch).init(device),
            pw1: Conv2dConfig::new([self.in_ch, ch1], [1, 1])
                .with_bias(false)
                .init(device),
            bn1b: BatchNormConfig::new(ch1).init(device),

            dw2: Conv2dConfig::new([ch1, ch1], [3, 3])
                .with_stride([2, 2])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1))
                .with_groups(ch1)
                .with_bias(false)
                .init(device),
            bn2a: BatchNormConfig::new(ch1).init(device),
            pw2: Conv2dConfig::new([ch1, ch2], [1, 1])
                .with_bias(false)
                .init(device),
            bn2b: BatchNormConfig::new(ch2).init(device),

            dw3: Conv2dConfig::new([ch2, ch2], [3, 3])
                .with_stride([2, 2])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1))
                .with_groups(ch2)
                .with_bias(false)
                .init(device),
            bn3a: BatchNormConfig::new(ch2).init(device),
            pw3: Conv2dConfig::new([ch2, ch3], [1, 1])
                .with_bias(false)
                .init(device),
            bn3b: BatchNormConfig::new(ch3).init(device),

            dw4: Conv2dConfig::new([ch3, ch3], [3, 3])
                .with_stride([2, 2])
                .with_padding(nn::PaddingConfig2d::Explicit(1, 1))
                .with_groups(ch3)
                .with_bias(false)
                .init(device),
            bn4a: BatchNormConfig::new(ch3).init(device),
            pw4: Conv2dConfig::new([ch3, ch4], [1, 1])
                .with_bias(false)
                .init(device),
            bn4b: BatchNormConfig::new(ch4).init(device),

            fc: LinearConfig::new(ch4, self.num_classes).init(device),

            gap: AdaptiveAvgPool2dConfig::new([1, 1]).init(),
            drop: DropoutConfig::new(self.p_drop).init(),
            act: Relu::new(),
        }
    }
}

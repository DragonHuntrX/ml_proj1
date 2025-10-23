use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::ImageDatasetItem},
    prelude::Backend,
    tensor::{Int, Tensor, TensorData},
};

#[derive(Clone)]
pub struct SkinImageItemRaw {
    pub image_bytes: Vec<u8>,
}

#[derive(Clone, Default)]
pub struct SkinImageBatcher {}

#[derive(Debug, Clone)]
pub struct SkinImageBatch<B: Backend> {
    pub images: Tensor<B, 4>,
    pub targets: Tensor<B, 1, Int>,
}

impl<B: Backend> Batcher<B, ImageDatasetItem, SkinImageBatch<B>> for SkinImageBatcher {
    fn batch(
        &self,
        items: Vec<ImageDatasetItem>,
        device: &<B as Backend>::Device,
    ) -> SkinImageBatch<B> {
        let (max_h, max_w) = items.iter().fold((0usize, 0usize), |(mh, mw), it| {
            (mh.max(it.image_height), mw.max(it.image_width))
        });
        let (c, max_h, max_w) = (3, max_h, max_w);

        let images = items
            .iter()
            .map(|item| {
                (
                    item.image
                        .iter()
                        .map(|pixel| match pixel {
                            burn::data::dataset::vision::PixelDepth::U8(v) => {
                                *v as f32 / u8::MAX as f32
                            }
                            burn::data::dataset::vision::PixelDepth::U16(v) => {
                                *v as f32 / u16::MAX as f32
                            }
                            burn::data::dataset::vision::PixelDepth::F32(v) => *v,
                        })
                        .collect(),
                    item.image_height,
                    item.image_width,
                )
            })
            .map(|(image, h, w)| TensorData::new(image, [1, h, w, c]))
            .map(|tensordata| Tensor::<B, 4>::from_data(tensordata, device))
            .map(|tensor| tensor.permute([0, 3, 1, 2]))
            // .map(|tensor| {
            //     let p_left = max_w - tensor.dims()[3];
            //     let p_bottom = max_h - tensor.dims()[2];
            //     tensor.pad((0, p_left, 0, p_bottom), 0.)
            // })
            .collect();

        let targets = items
            .iter()
            .map(|item| {
                Tensor::<B, 1, Int>::from_data(
                    [(match item.annotation {
                        burn::data::dataset::vision::Annotation::Label(v) => v,
                        _ => unreachable!(),
                    })],
                    device,
                )
            })
            .collect();

        let images = Tensor::cat(images, 0);
        let targets = Tensor::cat(targets, 0);

        SkinImageBatch { images, targets }
    }
}

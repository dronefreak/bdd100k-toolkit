# Citations for the segmentation models

If you use one of the pretrained segmentation models listed in this project, please cite its paper,
and the BDD100K dataset paper (see the main README). The models were trained on Cityscapes by their
authors and are evaluated here zero-shot on BDD100K or fine-tuned on it, so the Cityscapes paper applies
too. The ResNet-18 models start from the weights of
[zh320/realtime-semantic-segmentation-pytorch](https://github.com/zh320/realtime-semantic-segmentation-pytorch).

| Model | Cite |
|---|---|
| SegFormer B0 to B5 | SegFormer paper |
| Mask2Former Swin-T, Swin-S, Swin-L | Mask2Former paper |
| DeepLabV3 ResNet-18 | DeepLabV3 paper |
| DeepLabV3+ ResNet-18, ResNet-50 | DeepLabV3+ paper |
| FPN ResNet-18 | FPN paper |

## SegFormer

```bibtex
@inproceedings{xie2021segformer,
  title = {{SegFormer}: Simple and Efficient Design for Semantic Segmentation with Transformers},
  author = {Xie, Enze and Wang, Wenhai and Yu, Zhiding and Anandkumar, Anima and Alvarez, Jose M. and Luo, Ping},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year = {2021},
  eprint = {2105.15203},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2105.15203}
}
```

## Mask2Former

```bibtex
@inproceedings{cheng2022mask2former,
  title = {Masked-attention Mask Transformer for Universal Image Segmentation},
  author = {Cheng, Bowen and Misra, Ishan and Schwing, Alexander G. and Kirillov, Alexander and Girdhar, Rohit},
  booktitle = {IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2022},
  eprint = {2112.01527},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/2112.01527}
}
```

## DeepLabV3

```bibtex
@article{chen2017deeplabv3,
  title = {Rethinking Atrous Convolution for Semantic Image Segmentation},
  author = {Chen, Liang-Chieh and Papandreou, George and Schroff, Florian and Adam, Hartwig},
  journal = {arXiv preprint arXiv:1706.05587},
  year = {2017},
  url = {https://arxiv.org/abs/1706.05587}
}
```

## DeepLabV3+

```bibtex
@inproceedings{chen2018deeplabv3plus,
  title = {Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation},
  author = {Chen, Liang-Chieh and Zhu, Yukun and Papandreou, George and Schroff, Florian and Adam, Hartwig},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year = {2018},
  eprint = {1802.02611},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1802.02611}
}
```

## FPN

```bibtex
@inproceedings{lin2017fpn,
  title = {Feature Pyramid Networks for Object Detection},
  author = {Lin, Tsung-Yi and Doll{\'a}r, Piotr and Girshick, Ross and He, Kaiming and Hariharan, Bharath and Belongie, Serge},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2017},
  eprint = {1612.03144},
  archivePrefix = {arXiv},
  url = {https://arxiv.org/abs/1612.03144}
}
```

## Cityscapes

```bibtex
@inproceedings{cordts2016cityscapes,
  title = {The Cityscapes Dataset for Semantic Urban Scene Understanding},
  author = {Cordts, Marius and Omran, Mohamed and Ramos, Sebastian and Rehfeld, Timo and Enzweiler, Markus and Benenson, Rodrigo and Franke, Uwe and Roth, Stefan and Schiele, Bernt},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition (CVPR)},
  year = {2016}
}
```

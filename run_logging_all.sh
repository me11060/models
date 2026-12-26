#!/bin/bash

python run_logging.py resnet_imagenet
python run_logging.py bert/pretraining
python run_logging.py mobilenet_imagenet
python run_logging.py bert/sentence_prediction
python run_logging.py bert/sentence_prediction_text
python run_logging.py bert/squad
python run_logging.py bert/tagging
python run_logging.py bert/pretraining_dynamic
python run_logging.py bert/text_wiki_pretraining
python run_logging.py electra/pretraining
python run_logging.py basnet_duts
python run_logging.py bigbird/squad
python run_logging.py deep_mask_head_rcnn_resnetfpn_coco
python run_logging.py deep_mask_head_rcnn_spinenet_coco
python run_logging.py detr_coco
python run_logging.py detr_coco_tfrecord
python run_logging.py detr_coco_tfds
python run_logging.py mobilenet_edgetpu_v2_tiny
python run_logging.py mobilenet_edgetpu_v2_xs
python run_logging.py mobilenet_edgetpu_v2_s
python run_logging.py mobilenet_edgetpu_v2_m
python run_logging.py mobilenet_edgetpu_v2_l
python run_logging.py mobilenet_edgetpu
python run_logging.py mobilenet_edgetpu_dm0p75
python run_logging.py mobilenet_edgetpu_dm1p25
python run_logging.py mobilenet_edgetpu_dm1p5
python run_logging.py mobilenet_edgetpu_dm1p75
python run_logging.py autoseg_edgetpu_backbone_xs
python run_logging.py autoseg_edgetpu_backbone_s
python run_logging.py autoseg_edgetpu_backbone_m
python run_logging.py vit_imagenet_mae_linear_probe
python run_logging.py mae_imagenet
python run_logging.py vit_imagenet_mae_finetune
python run_logging.py vit_imagenet_scratch
python run_logging.py maxvit_imagenet
python run_logging.py retinanet_maxvit_coco
python run_logging.py maxvit_seg_pascal
python run_logging.py maxvit_seg_coco
python run_logging.py mosaic_mnv35_cityscapes
python run_logging.py mosaic_mnv35_cityscapes_qat
python run_logging.py movinet_kinetics600
python run_logging.py perceiver/word_piece_sentence_prediction
python run_logging.py perceiver/word_piece_raw_sentence_prediction
python run_logging.py perceiver/wordpiece_pretrain
python run_logging.py resnet_imagenet_pruning
python run_logging.py mobilenet_imagenet_pruning
python run_logging.py bert/squad_qat
python run_logging.py resnet_imagenet_qat
python run_logging.py mobilenet_imagenet_qat
python run_logging.py retinanet_mobile_coco_qat
python run_logging.py simclr_pretraining_imagenet
python run_logging.py simclr_finetuning_imagenet
python run_logging.py token_drop_bert/pretraining
python run_logging.py video_ssl_pretrain_kinetics400
python run_logging.py video_ssl_linear_eval_kinetics400
python run_logging.py video_ssl_pretrain_kinetics600
python run_logging.py video_ssl_linear_eval_kinetics600
python run_logging.py seg_unet3d_test
python run_logging.py yolo_darknet
python run_logging.py scaled_yolo
python run_logging.py coco_yolov7
python run_logging.py coco_yolov7tiny
python run_logging.py coco91_yolov7tiny
python run_logging.py coco_yolov7x
python run_logging.py coco_yolov7_nano
python run_logging.py coco_yolov7_pico
python run_logging.py yt8m_experiment
python run_logging.py resnet_rs_imagenet
python run_logging.py revnet_imagenet
python run_logging.py deit_imagenet_pretrain
python run_logging.py vit_imagenet_pretrain
python run_logging.py vit_imagenet_finetune
python run_logging.py fasterrcnn_resnetfpn_coco
python run_logging.py maskrcnn_resnetfpn_coco
python run_logging.py maskrcnn_spinenet_coco
python run_logging.py cascadercnn_spinenet_coco
python run_logging.py maskrcnn_mobilenet_coco
python run_logging.py retinanet_resnetfpn_coco
python run_logging.py retinanet_spinenet_coco
python run_logging.py retinanet_mobile_coco
python run_logging.py seg_deeplabv3_pascal
python run_logging.py seg_deeplabv3plus_pascal
python run_logging.py seg_resnetfpn_pascal
python run_logging.py mnv2_deeplabv3_pascal
python run_logging.py seg_deeplabv3plus_cityscapes
python run_logging.py mnv2_deeplabv3_cityscapes
python run_logging.py mnv2_deeplabv3plus_cityscapes
python run_logging.py video_classification_ucf101
python run_logging.py video_classification_kinetics400
python run_logging.py video_classification_kinetics600
python run_logging.py video_classification_kinetics700
python run_logging.py video_classification_kinetics700_2020
python run_logging.py bert/sentence_prediction --config_file official/nlp/configs/models/albert_base.yaml --config_file official/nlp/configs/experiments/glue_mnli_matched.yaml
python run_logging.py bert/sentence_prediction --config_file official/nlp/configs/models/bert_en_uncased_base.yaml --config_file official/nlp/configs/experiments/glue_mnli_matched.yaml
python run_logging.py bert/sentence_prediction_text --config_file official/nlp/configs/models/albert_base.yaml --config_file official/nlp/configs/experiments/glue_mnli_text.yaml
python run_logging.py bert/sentence_prediction_text --config_file official/nlp/configs/models/bert_en_uncased_base.yaml --config_file official/nlp/configs/experiments/glue_mnli_text.yaml
python run_logging.py bert/squad --config_file official/nlp/configs/models/albert_base.yaml --config_file official/nlp/configs/experiments/squad_v1.yaml
python run_logging.py bert/squad --config_file official/nlp/configs/models/bert_en_uncased_base.yaml --config_file official/nlp/configs/experiments/squad_v1.yaml
python run_logging.py bert/pretraining --config_file official/nlp/configs/models/albert_base.yaml --config_file official/nlp/configs/experiments/wiki_books_pretrain.yaml
python run_logging.py bert/pretraining --config_file official/nlp/configs/models/bert_en_uncased_base.yaml --config_file official/nlp/configs/experiments/wiki_books_pretrain.yaml
python run_logging.py bert/text_wiki_pretraining --config_file official/nlp/configs/models/albert_base.yaml --config_file official/nlp/configs/experiments/wiki_tfds_pretrain.yaml
python run_logging.py bert/text_wiki_pretraining --config_file official/nlp/configs/models/bert_en_uncased_base.yaml --config_file official/nlp/configs/experiments/wiki_tfds_pretrain.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_fpn_600epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_fpn_72epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_fpn_cascade_600epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_fpn_cascade_72epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_nasfpn_600epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_nasfpn_72epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_nasfpn_cascade_600epochs.yaml
python run_logging.py fasterrcnn_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/faster_rcnn/fastrcnn_resnet101_nasfpn_cascade_72epochs.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/retinanet/retinanet_resnet101_fpn_600epochs.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/retinanet/retinanet_resnet101_fpn_72epochs.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/retinanet/retinanet_resnet101_nasfpn_600epochs.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/projects/backbone_reuse/configs/experiments/retinanet/retinanet_resnet101_nasfpn_72epochs.yaml
python run_logging.py basnet_duts --config_file official/projects/basnet/configs/experiments/basnet_dut_gpu.yaml
python run_logging.py bigbird/glue --config_file official/projects/bigbird/experiments/glue_mnli_matched.yaml
python run_logging.py centernet_hourglass_coco --config_file official/projects/centernet/configs/experiments/coco-centernet-hourglass-gpu.yaml
python run_logging.py centernet_hourglass_coco --config_file official/projects/centernet/configs/experiments/coco-centernet-hourglass-tpu.yaml
python run_logging.py deep_mask_head_rcnn_spinenet_coco --config_file official/projects/deepmac_maskrcnn/configs/experiments/deep_mask_head_rcnn_nonvoc_spinenet143_hg52.yaml
python run_logging.py deep_mask_head_rcnn_resnetfpn_coco --config_file official/projects/deepmac_maskrcnn/configs/experiments/deep_mask_head_rcnn_voc_r101_hg52.yaml
python run_logging.py deep_mask_head_rcnn_resnetfpn_coco --config_file official/projects/deepmac_maskrcnn/configs/experiments/deep_mask_head_rcnn_voc_r50.yaml
python run_logging.py deep_mask_head_rcnn_resnetfpn_coco --config_file official/projects/deepmac_maskrcnn/configs/experiments/deep_mask_head_rcnn_voc_r50_hg52.yaml
python run_logging.py deep_mask_head_rcnn_spinenet_coco --config_file official/projects/deepmac_maskrcnn/configs/experiments/deep_mask_head_rcnn_voc_spinenet143_hg52.yaml
python run_logging.py bert/sentence_prediction --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/mobilebert_baseline.yaml --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/glue_mnli.yaml
python run_logging.py bert/sentence_prediction --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/mobilebert_edgetpu_m.yaml --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/glue_mnli.yaml
python run_logging.py bert/sentence_prediction --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/mobilebert_edgetpu_s.yaml --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/glue_mnli.yaml
python run_logging.py bert/sentence_prediction --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/mobilebert_edgetpu_xs.yaml --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/glue_mnli.yaml
python run_logging.py bert/sentence_prediction --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/mobilebert_edgetpu_xxs.yaml --config_file official/projects/edgetpu/nlp/experiments/downstream_tasks/glue_mnli.yaml
python run_logging.py rcnn_maxvit_coco --config_file official/projects/maxvit/configs/experiments/coco_maxvitb_i640_crcnn.yaml
python run_logging.py rcnn_maxvit_coco --config_file official/projects/maxvit/configs/experiments/coco_maxvitb_i896_crcnn.yaml
python run_logging.py rcnn_maxvit_coco --config_file official/projects/maxvit/configs/experiments/coco_maxvits_i896_crcnn.yaml
python run_logging.py rcnn_maxvit_coco --config_file official/projects/maxvit/configs/experiments/coco_maxvitt_i640_crcnn.yaml
python run_logging.py rcnn_maxvit_coco --config_file official/projects/maxvit/configs/experiments/coco_maxvitxl_i896_crcnn.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitb_imagenet_i384.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitb_imagenet_i512.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitl_imagenet_i384.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitl_imagenet_i512.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitxl_imagenet_i384.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/finetune_maxvitxl_imagenet_i512.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_base_imagenet.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_base_imagenet_gpu.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_large_imagenet.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_large_imagenet_gpu.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_small_imagenet.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_small_imagenet_gpu.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_tiny_imagenet.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_xlarge_imagenet.yaml
python run_logging.py maxvit_imagenet --config_file official/projects/maxvit/configs/experiments/maxvit_xlarge_imagenet_gpu.yaml
python run_logging.py retinanet_maxvit_coco --config_file official/projects/maxvit/configs/experiments/retinanet_maxvit_base_coco_i1280_tpu.yaml
python run_logging.py retinanet_maxvit_coco --config_file official/projects/maxvit/configs/experiments/retinanet_maxvit_base_coco_i640_tpu.yaml
python run_logging.py maxvit_seg_coco --config_file official/projects/maxvit/configs/experiments/seg_coco_maxvits_i640.yaml
python run_logging.py maxvit_seg_pascal --config_file official/projects/maxvit/configs/experiments/seg_pascal_maxvits_i512.yaml
python run_logging.py bert/pretraining --config_file official/projects/mobilebert/experiments/en_uncased_student.yaml
python run_logging.py bert/pretraining --config_file official/projects/mobilebert/experiments/en_uncased_teacher.yaml
python run_logging.py mosaic_mnv35_cityscapes --config_file official/projects/mosaic/configs/experiments/mosaic_mnv35_cityscapes_tfds_tpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a0_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a0_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a0_k600_cpu_local.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a0_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a0_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a1_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a1_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a1_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a1_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a2_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a2_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a2_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a2_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a3_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a3_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a3_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a3_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a4_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a4_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a4_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a4_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a5_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a5_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a5_stream_gpu.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_a5_stream_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_t0_k600_8x8.yaml
python run_logging.py movinet_kinetics600 --config_file official/projects/movinet/configs/yaml/movinet_t0_stream_k600_8x8.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_cola.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_mnli_m.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_mnli_mm.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_mrpc.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_qnli.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_qqp.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_rte.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_sst.yaml
python run_logging.py perceiver/word_piece_sentence_prediction --config_file official/projects/perceiver/configs/experiments/glue_stsb.yaml
python run_logging.py perceiver/wordpiece_pretrain --config_file official/projects/perceiver/configs/experiments/wiki_books_pretrain.yaml
python run_logging.py simclr_pretraining --config_file official/projects/simclr/configs/experiments/cifar_simclr_pretrain.yaml
python run_logging.py simclr_finetuning_imagenet --config_file official/projects/simclr/configs/experiments/imagenet_simclr_finetune_gpu.yaml
python run_logging.py simclr_finetuning_imagenet --config_file official/projects/simclr/configs/experiments/imagenet_simclr_finetune_tpu.yaml
python run_logging.py simclr_pretraining_imagenet --config_file official/projects/simclr/configs/experiments/imagenet_simclr_pretrain_gpu.yaml
python run_logging.py simclr_pretraining_imagenet --config_file official/projects/simclr/configs/experiments/imagenet_simclr_pretrain_tpu.yaml
python run_logging.py token_drop_bert/pretraining --config_file official/projects/token_dropping/wiki_books_pretrain.yaml --config_file official/projects/token_dropping/bert_en_uncased_base_token_drop.yaml
python run_logging.py token_drop_bert/pretraining --config_file official/projects/token_dropping/wiki_books_pretrain_sequence_pack.yaml --config_file official/projects/token_dropping/bert_en_uncased_base_token_drop.yaml
python run_logging.py video_ssl_linear_eval_kinetics600 --config_file official/projects/video_ssl/configs/experiments/cvrl_linear_eval_k600.yaml
python run_logging.py video_ssl_pretrain_kinetics600 --config_file official/projects/video_ssl/configs/experiments/cvrl_pretrain_k600_200ep.yaml
python run_logging.py maskrcnn_resnetfpn_coco --config_file official/projects/waste_identification_ml/fine_tuning/TF-Mask-RCNN/config.yaml
python run_logging.py maskrcnn_resnetfpn_coco --config_file official/projects/waste_identification_ml/model_retraining/config/config_v1.yaml
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/darknet/csp_darknet53.yaml
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/darknet/csp_darknet53_tfds.yaml
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/darknet/darknet53.yaml
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/darknet/darknet53_tfds.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_csp_640_gpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_csp_640_tpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_l_p5_896_gpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_l_p5_896_tpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_l_p6_1280_gpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_l_p6_1280_tpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/detection/yolo_l_p7_1536_tpu.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/scaled-yolo/tpu/640.yaml
python run_logging.py scaled_yolo --config_file official/projects/yolo/configs/experiments/yolov4/detection/scaled_yolov4_1280_gpu.yaml
python run_logging.py yolo_darknet --config_file official/projects/yolo/configs/experiments/yolov4/detection/yolov4_512_tpu.yaml
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/yolov4/imagenet_pretraining/cspdarknet53_256_tpu.yaml
python run_logging.py coco_yolov7 --config_file official/projects/yolo/configs/experiments/yolov7/detection/yolov7.yaml
python run_logging.py coco_yolov7 --config_file official/projects/yolo/configs/experiments/yolov7/detection/yolov7_gpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv1_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv2_gpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv2_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv3.5_avg_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv3.5_avgseg_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv3large_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv3small_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_conv_large_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_conv_medium_seg_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_conv_medium_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_conv_small_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_hybrid_large_tpu.yaml
python run_logging.py mobilenet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_mobilenetv4_hybrid_medium_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet101_deeplab_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet101_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet152_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet26_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet50_deeplab_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet50_gpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet50_tfds_tpu.yaml
python run_logging.py resnet_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnet50_tpu.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs101_i160.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs101_i192.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs152_i192.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs152_i224.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs152_i256.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs200_i256.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs270_i256.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs350_i256.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs350_i320.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs420_i320.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs50_i160.yaml
python run_logging.py resnet_rs_imagenet --config_file official/vision/configs/experiments/image_classification/imagenet_resnetrs50_i160_gpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitb16_i224_gpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitb16_i224_tpu.yaml
python run_logging.py vit_imagenet_finetune --config_file official/vision/configs/experiments/image_classification/imagenet_vitb16_i384_gpu.yaml
python run_logging.py vit_imagenet_finetune --config_file official/vision/configs/experiments/image_classification/imagenet_vitb16_i384_tpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitl16_i224_gpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitl16_i224_tpu.yaml
python run_logging.py vit_imagenet_finetune --config_file official/vision/configs/experiments/image_classification/imagenet_vitl16_i384_gpu.yaml
python run_logging.py vit_imagenet_finetune --config_file official/vision/configs/experiments/image_classification/imagenet_vitl16_i384_tpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vits16_i224_gpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vits16_i224_tpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitti16_i224_gpu.yaml
python run_logging.py deit_imagenet_pretrain --config_file official/vision/configs/experiments/image_classification/imagenet_vitti16_i224_tpu.yaml
python run_logging.py maskrcnn_mobilenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_mobilenetv2_mrcnn_tpu.yaml
python run_logging.py cascadercnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet143_cascadercnn_tpu.yaml
python run_logging.py maskrcnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet143_mrcnn_tpu.yaml
python run_logging.py cascadercnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet49_cascadercnn_tpu.yaml
python run_logging.py maskrcnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet49_mrcnn_tpu.yaml
python run_logging.py cascadercnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet96_cascadercnn_tpu.yaml
python run_logging.py maskrcnn_spinenet_coco --config_file official/vision/configs/experiments/maskrcnn/coco_spinenet96_mrcnn_tpu.yaml
python run_logging.py maskrcnn_resnetfpn_coco --config_file official/vision/configs/experiments/maskrcnn/r50fpn_640_coco_scratch_tpu4x4.yaml
python run_logging.py retinanet_mobile_coco --config_file official/vision/configs/experiments/retinanet/coco_mobilenetv2_tpu.yaml
python run_logging.py retinanet_mobile_coco --config_file official/vision/configs/experiments/retinanet/coco_mobilenetv3.5_avg_tpu.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet143_gpu_multiworker_mirrored.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet143_tpu.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet190_tpu.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet49_gpu_multiworker_mirrored.yaml
python run_logging.py retinanet_mobile_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet49_mobile_tpu.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet49_tpu.yaml
python run_logging.py retinanet_mobile_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet49s_mobile_tpu.yaml
python run_logging.py retinanet_mobile_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet49xs_mobile_tpu.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet96_gpu_multiworker_mirrored.yaml
python run_logging.py retinanet_spinenet_coco --config_file official/vision/configs/experiments/retinanet/coco_spinenet96_tpu.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/vision/configs/experiments/retinanet/resnet50fpn_coco_tfds_tpu.yaml
python run_logging.py retinanet_resnetfpn_coco --config_file official/vision/configs/experiments/retinanet/resnet50fpn_coco_tpu4x4_benchmark.yaml
python run_logging.py seg_deeplabv3plus_cityscapes --config_file official/vision/configs/experiments/semantic_segmentation/deeplabv3plus_resnet101_cityscapes_gpu.yaml
python run_logging.py seg_deeplabv3plus_cityscapes --config_file official/vision/configs/experiments/semantic_segmentation/deeplabv3plus_resnet101_cityscapes_gpu_multiworker_mirrored.yaml
python run_logging.py seg_deeplabv3plus_cityscapes --config_file official/vision/configs/experiments/semantic_segmentation/deeplabv3plus_resnet101_cityscapes_tfds_tpu.yaml
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_3d-resnet50_tpu.yaml
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_slowonly16x4_tpu.yaml
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_slowonly8x8_tpu.yaml
python run_logging.py video_classification_kinetics600 --config_file official/vision/configs/experiments/video_classification/k600_3d-resnet50_tpu.yaml
python run_logging.py video_classification_kinetics600 --config_file official/vision/configs/experiments/video_classification/k600_3d-resnet50g_tpu.yaml
python run_logging.py video_classification_kinetics600 --config_file official/vision/configs/experiments/video_classification/k600_slowonly8x8_tpu.yaml
python run_logging.py resnet_imagenet --model_id 10
python run_logging.py resnet_imagenet --model_id 18
python run_logging.py resnet_imagenet --model_id 26
python run_logging.py resnet_imagenet --model_id 34
python run_logging.py resnet_imagenet --model_id 50
python run_logging.py resnet_imagenet --model_id 101
python run_logging.py resnet_imagenet --model_id 152
python run_logging.py resnet_imagenet --model_id 200
python run_logging.py resnet_imagenet --model_id 270
python run_logging.py resnet_imagenet --model_id 350
python run_logging.py resnet_imagenet --model_id 420
python run_logging.py mobilenet_imagenet --model_id MobileNetV1
python run_logging.py mobilenet_imagenet --model_id MobileNetV2
python run_logging.py mobilenet_imagenet --model_id MobileNetV3Large
python run_logging.py mobilenet_imagenet --model_id MobileNetV3Small
python run_logging.py mobilenet_imagenet --model_id MobileNetV3EdgeTPU
python run_logging.py mobilenet_imagenet --model_id MobileNetMultiMAX
python run_logging.py mobilenet_imagenet --model_id MobileNetMultiAVG
python run_logging.py mobilenet_imagenet --model_id MobileNetMultiAVGSeg
python run_logging.py mobilenet_imagenet --model_id MobileNetMultiMAXSeg
python run_logging.py mobilenet_imagenet --model_id MobileNetV3SmallReducedFilters
python run_logging.py mobilenet_imagenet --model_id MobileNetV4ConvSmall
python run_logging.py mobilenet_imagenet --model_id MobileNetV4ConvMedium
python run_logging.py mobilenet_imagenet --model_id MobileNetV4ConvLarge
python run_logging.py mobilenet_imagenet --model_id MobileNetV4HybridMedium
python run_logging.py mobilenet_imagenet --model_id MobileNetV4HybridLarge
python run_logging.py mobilenet_imagenet --model_id MobileNetV4ConvMediumSeg
python run_logging.py revnet_imagenet --model_id 38
python run_logging.py revnet_imagenet --model_id 56
python run_logging.py revnet_imagenet --model_id 104
python run_logging.py seg_deeplabv3_pascal --model_id 50
python run_logging.py seg_deeplabv3_pascal --model_id 101
python run_logging.py seg_deeplabv3_pascal --model_id 152
python run_logging.py seg_deeplabv3_pascal --model_id 200
python run_logging.py retinanet_spinenet_coco --model_id 49S
python run_logging.py retinanet_spinenet_coco --model_id 49
python run_logging.py retinanet_spinenet_coco --model_id 96
python run_logging.py retinanet_spinenet_coco --model_id 143
python run_logging.py retinanet_spinenet_coco --model_id 143L
python run_logging.py retinanet_spinenet_coco --model_id 190
python run_logging.py retinanet_mobile_coco --model_id 49
python run_logging.py retinanet_mobile_coco --model_id 49S
python run_logging.py retinanet_mobile_coco --model_id 49XS
python run_logging.py vit_imagenet_pretrain --model_id vit-ti16
python run_logging.py vit_imagenet_pretrain --model_id vit-s16
python run_logging.py vit_imagenet_pretrain --model_id vit-b16
python run_logging.py vit_imagenet_pretrain --model_id vit-b32
python run_logging.py vit_imagenet_pretrain --model_id vit-l16
python run_logging.py vit_imagenet_pretrain --model_id vit-l32
python run_logging.py vit_imagenet_pretrain --model_id vit-e14
python run_logging.py video_classification_kinetics400 --model_id 50
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 50
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 101
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 152
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 200
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 270
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 300
python run_logging.py video_classification_kinetics400 --config_file official/vision/configs/experiments/video_classification/k400_resnet3drs_50_tpu.yaml --model_id 350
python run_logging.py movinet_kinetics600 --model_id a0
python run_logging.py movinet_kinetics600 --model_id a1
python run_logging.py movinet_kinetics600 --model_id a2
python run_logging.py movinet_kinetics600 --model_id a3
python run_logging.py movinet_kinetics600 --model_id a4
python run_logging.py movinet_kinetics600 --model_id a5
python run_logging.py movinet_kinetics600 --model_id t0
python run_logging.py maxvit_imagenet --model_id maxvit-tiny-for-test
python run_logging.py maxvit_imagenet --model_id maxvit-tiny
python run_logging.py maxvit_imagenet --model_id maxvit-small
python run_logging.py maxvit_imagenet --model_id maxvit-base
python run_logging.py maxvit_imagenet --model_id maxvit-large
python run_logging.py maxvit_imagenet --model_id maxvit-xlarge
python run_logging.py darknet_classification --config_file official/projects/yolo/configs/experiments/darknet/darknet53.yaml --model_id darknet53
python run_logging.py coco_yolov7 --model_id yolov7-nano
python run_logging.py coco_yolov7 --model_id yolov7-tiny
python run_logging.py coco_yolov7 --config_file official/projects/yolo/configs/experiments/yolov7/detection/yolov7.yaml --model_id yolov7
python run_logging.py coco_yolov7 --model_id yolov7x
python run_logging.py mobilenet_edgetpu --model_id mobilenet_edgetpu
python run_logging.py mobilenet_edgetpu --model_id mobilenet_edgetpu_dm0p75
python run_logging.py mobilenet_edgetpu --model_id mobilenet_edgetpu_dm1p25
python run_logging.py mobilenet_edgetpu --model_id mobilenet_edgetpu_dm1p5
python run_logging.py mobilenet_edgetpu --model_id mobilenet_edgetpu_dm1p75
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2_tiny
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2_xs
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2_s
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2_m
python run_logging.py mobilenet_edgetpu_v2_s --model_id mobilenet_edgetpu_v2_l
python run_logging.py mobilenet_edgetpu_v2_s --model_id autoseg_edgetpu_backbone_xs
python run_logging.py mobilenet_edgetpu_v2_s --model_id autoseg_edgetpu_backbone_s
python run_logging.py mobilenet_edgetpu_v2_s --model_id autoseg_edgetpu_backbone_m

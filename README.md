# OcclupanID
OcclupanID is a Java based neural network designed to classify images of occlupanid to their genus/species. It uses [SqueezeNet](https://github.com/forresti/SqueezeNet) and [Deeplearning4j](https://deeplearning4j.konduit.ai/) along with (currently) [1800 images](https://github.com/mtheory7/OcclupanID/tree/main/trainingData/data) (150 images for 12 classes) to train.

Currently, the model is very accurate - validation during training reports >99% accuracy - running the final model on all 1800 images only misclassifies 3 images - training time for most recent version took ~9.50 hours to complete.

Genus/species names come from the amazing [HORG - The Holotypic Occlupanid Research Group](https://www.horg.com/horg/)

Genus/species currently supported, more to come:
- Admordorsum floridensis
- Admordorsum grongingensis
- Aspericardis lehmeri
- Concaviceps scobifolium
- Genevertonicus quimbyi
- Neotessera vitripalpus
- Palpatophora glyphodorsalis
- Palpatophora utiliformis
- Palpatophora utiliformis grandis
- Porrectofrontus mechadeus
- Unidentia oblongaris
- Unidentia obtusamaxilla azureus

### Notes on training with CUDA/GPU

CUDA/GPU training for this repository is possible, you need only to comment out or replace this chunk of the pom.xml...
```
<!-- START OF NATIVE/CPU SETUP -->
<dependency>
    <groupId>org.nd4j</groupId>
    <artifactId>nd4j-native</artifactId>
    <version>${dl4j-master.version}</version>
</dependency>
<!-- END OF NATIVE/CPU SETUP -->
```
and uncomment/use this chunk instead...
```
<!-- START OF CUDA/GPU SETUP -->
<dependency>
    <groupId>org.nd4j</groupId>
    <artifactId>nd4j-cuda-11.6-platform</artifactId>
    <version>${dl4j-master.version}</version>
</dependency>
<dependency>
    <groupId>org.bytedeco</groupId>
    <artifactId>cuda</artifactId>
    <version>11.6-8.3-1.5.7</version>
    <classifier>linux-x86_64-redist</classifier>
</dependency>
<!-- END OF CUDA/GPU SETUP -->
```

Improvements to come...
- Support for more occlupanid genus/species
- ~~Remove hard-coded String paths to /data, /models, etc.~~
- ~~Make JAR easily runnable using properties file or JSON configuration~~
- ~~Support for CUDA-compatible training (for AWS, local GPUs, etc.)~~
# [OcclupanID](https://thespecial314.com/)
OcclupanID is a Java based neural network designed to classify images of occlupanid by their genus/species. It uses [SqueezeNet](https://github.com/forresti/SqueezeNet) and [Deeplearning4j](https://deeplearning4j.konduit.ai/) along with (currently) [1800 images](https://github.com/mtheory7/OcclupanID/tree/main/trainingData/data_resized) (150 images for 12 classes) to train, split into 60%/20%/20% for train/validate/test respectively. Currently, the model is very accurate - validation during training reports >99% accuracy - running the final model on all 1800 images only misclassifies 3 images - training time for most recent version took ~9.50 hours to complete.

The most recent training run [logs](https://github.com/mtheory7/OcclupanID/tree/main/logs) look like the following. The evaluation phase at the end of training uses the last 20% of images that were never before seen during training, so should be a relatively accurate representation of the performance of the network/model.
```
03:51:53.073 [main] INFO  com.mtheory7.model.OcclupanidModelTrainer - Evaluating best model accuracy using testing data directory...
03:52:30.777 [main] INFO  com.mtheory7.model.OcclupanidModelTrainer - 

========================Evaluation Metrics========================
 # of classes:    12
 Accuracy:        0.9972
 Precision:       0.9973
 Recall:          0.9972
 F1 Score:        0.9972
Precision, recall & F1: macro-averaged (equally weighted avg. of 12 classes)


=========================Confusion Matrix=========================
  0  1  2  3  4  5  6  7  8  9 10 11
-------------------------------------
 30  0  0  0  0  0  0  0  0  0  0  0 | 0 = AdmordorsumFloridensis
  0 30  0  0  0  0  0  0  0  0  0  0 | 1 = AdmordorsumGrongingensis
  0  0 30  0  0  0  0  0  0  0  0  0 | 2 = AspericardisLehmeri
  0  0  0 30  0  0  0  0  0  0  0  0 | 3 = ConcavicepsScobifolium
  0  0  0  0 30  0  0  0  0  0  0  0 | 4 = GenevertonicusQuimbyi
  0  0  0  0  0 30  0  0  0  0  0  0 | 5 = NeotesseraVitripalpus
  0  0  0  0  0  0 30  0  0  0  0  0 | 6 = PalpatophoraGlyphodorsalis
  0  0  0  0  0  0  1 29  0  0  0  0 | 7 = PalpatophoraUtiliformis
  0  0  0  0  0  0  0  0 30  0  0  0 | 8 = PalpatophoraUtiliformisGrandis
  0  0  0  0  0  0  0  0  0 30  0  0 | 9 = PorrectofrontusMechadeus
  0  0  0  0  0  0  0  0  0  0 30  0 | 10 = UnidentiaOblongaris
  0  0  0  0  0  0  0  0  0  0  0 30 | 11 = UnidentiaObtusamaxillaAzureus
```

### Running this repository
To use this repository, perform the following command to build a fat jar that includes all necessary libraries for executing

```mvn clean package```

To run, execute the following command referencing your configuration JSON file

```java -jar OcclupanID-1.4.1.jar --config <PathToJSONConfigFile>\OcclupanIDconfig.json```

### JSON Configuration file
This configuration file allows changes to be made to the training setup without having to recompile the jar file. Make changes as desired and/or as new occlupanid classes/images are added.
```json
{
  "batchSize": 16,
  "batchSizeValidation": 4,
  "channels": 3,
  "classNames": [
    "AdmordorsumFloridensis",
    "AdmordorsumGrongingensis",
    "AspericardisLehmeri",
    "ConcavicepsScobifolium",
    "GenevertonicusQuimbyi",
    "NeotesseraVitripalpus",
    "PalpatophoraGlyphodorsalis",
    "PalpatophoraUtiliformis",
    "PalpatophoraUtiliformisGrandis",
    "PorrectofrontusMechadeus",
    "UnidentiaOblongaris",
    "UnidentiaObtusamaxillaAzureus"
  ],
  "dataPath": "C:/Users/thesp/Code/OcclupanID/trainingData/data_resized",
  "dataPathTransformed": "C:/Users/thesp/Code/OcclupanID/trainingData/transformed",
  "epochEarlyStop": 20,
  "epochMax": 100,
  "imageHeight": 224,
  "imageWidth": 224,
  "learningRate": 1e-4,
  "modelSaveFile": "deeplearning4jOcclupanidModel1.4.1.zip",
  "modelSavePath": "C:/Users/thesp/Code/OcclupanID/models",
  "seed": 12345,
  "uiStatsEnabled": true
}
```

### [Backend](https://github.com/mtheory7/OcclupanID-service)
The backend is Java / Spring Boot based and provides and endpoint to allow an image to be classified against the neural network model as a result of this repository.

### [Frontend](https://github.com/mtheory7/occlupanid-ui)
The frontend is React / JavaScript based and allows a user to upload or take a picture of an occlupanid for classification. The UI displays the results in descending order of confidence based on the backend/model's prediction.

## Genus/species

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
- ~~Improved data augmentation for training~~
- ~~Deploy frontend~~
- ~~Deploy backend~~

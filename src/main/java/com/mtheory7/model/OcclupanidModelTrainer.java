package com.mtheory7.model;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.mtheory7.config.OcclupanIDConfig;
import com.mtheory7.listener.ProgressEpochListener;
import com.mtheory7.processor.FeatureSpatialAugmentPreProcessor;
import com.mtheory7.utils.Greyscale3ChannelTransform;
import org.datavec.api.io.filters.BalancedPathFilter;
import org.datavec.api.io.labels.ParentPathLabelGenerator;
import org.datavec.api.split.FileSplit;
import org.datavec.api.split.InputSplit;
import org.datavec.image.loader.NativeImageLoader;
import org.datavec.image.recordreader.ImageRecordReader;
import org.datavec.image.transform.CropImageTransform;
import org.datavec.image.transform.ImageTransform;
import org.datavec.image.transform.PipelineImageTransform;
import org.deeplearning4j.core.storage.StatsStorage;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.datasets.iterator.file.FileDataSetIterator;
import org.deeplearning4j.earlystopping.EarlyStoppingConfiguration;
import org.deeplearning4j.earlystopping.EarlyStoppingResult;
import org.deeplearning4j.earlystopping.saver.LocalFileGraphSaver;
import org.deeplearning4j.earlystopping.scorecalc.DataSetLossCalculator;
import org.deeplearning4j.earlystopping.termination.MaxEpochsTerminationCondition;
import org.deeplearning4j.earlystopping.termination.ScoreImprovementEpochTerminationCondition;
import org.deeplearning4j.earlystopping.trainer.EarlyStoppingGraphTrainer;
import org.deeplearning4j.nn.api.Layer;
import org.deeplearning4j.nn.conf.layers.GlobalPoolingLayer;
import org.deeplearning4j.nn.conf.layers.OutputLayer;
import org.deeplearning4j.nn.conf.layers.PoolingType;
import org.deeplearning4j.nn.graph.ComputationGraph;
import org.deeplearning4j.nn.transferlearning.FineTuneConfiguration;
import org.deeplearning4j.nn.transferlearning.TransferLearning;
import org.deeplearning4j.nn.transferlearning.TransferLearningHelper;
import org.deeplearning4j.optimize.listeners.ScoreIterationListener;
import org.deeplearning4j.ui.api.UIServer;
import org.deeplearning4j.ui.model.stats.StatsListener;
import org.deeplearning4j.ui.model.storage.FileStatsStorage;
import org.deeplearning4j.zoo.PretrainedType;
import org.deeplearning4j.zoo.model.SqueezeNet;
import org.nd4j.common.primitives.Pair;
import org.nd4j.evaluation.classification.Evaluation;
import org.nd4j.linalg.activations.Activation;
import org.nd4j.linalg.dataset.AsyncDataSetIterator;
import org.nd4j.linalg.dataset.DataSet;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.preprocessor.DataNormalization;
import org.nd4j.linalg.dataset.api.preprocessor.VGG16ImagePreProcessor;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.learning.config.Adam;
import org.nd4j.linalg.lossfunctions.LossFunctions;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;

public class OcclupanidModelTrainer {
    protected static final Logger log = LoggerFactory.getLogger(OcclupanidModelTrainer.class);

    public void trainModelAndSave(OcclupanIDConfig config) throws IOException {
        log.info("OcclupanIDConfig setup: {}", new ObjectMapper().writeValueAsString(config));

        String modelCheckpointPath = config.modelSavePath + File.separator + "checkpoints";
        String modelFileName = config.modelSavePath + File.separator + config.modelSaveFile;
        Files.createDirectories(Path.of(modelCheckpointPath));

        log.info("Calling setAutoGcWindow...");
        Nd4j.getMemoryManager().setAutoGcWindow(5000);

        // Image-space transforms that must execute before fire7_concat featurization:
        // Pass 0: null (100% clean canonical image)
        // Pass 1: 5px crop (100%) + 3-channel greyscale (50%)
        log.info("Preparing deterministic image-space transforms for caching...");
        PipelineImageTransform cropAndGreyscaleTransform = new PipelineImageTransform(Arrays.asList(
                new Pair<>(new CropImageTransform(new Random(config.seed), 5), 1.0),
                new Pair<>(new Greyscale3ChannelTransform(), 0.5)
        ), false);
        List<ImageTransform> trainTransforms = Arrays.asList(null, cropAndGreyscaleTransform);

        log.info("Splitting and preparing training data...");
        FileSplit fileSplit = new FileSplit(new File(config.dataPath), NativeImageLoader.ALLOWED_FORMATS, new Random(config.seed));
        ParentPathLabelGenerator labelMaker = new ParentPathLabelGenerator();
        BalancedPathFilter pathFilter = new BalancedPathFilter(
                new Random(config.seed),
                NativeImageLoader.ALLOWED_FORMATS,
                labelMaker
        );
        InputSplit[] splits = fileSplit.sample(pathFilter, 60, 20, 20);
        log.info("Image counts... trainSplit: {} | valSplit: {} | testSplit: {}", splits[0].length(), splits[1].length(), splits[2].length());

        // Validate folder labels against config.classNames before featurizing
        try (ImageRecordReader labelCheckRR = new ImageRecordReader(config.imageHeight, config.imageWidth, config.channels, labelMaker)) {
            labelCheckRR.initialize(splits[0], null);
            List<String> detectedLabels = labelCheckRR.getLabels();
            log.info("Detected training labels: {}", detectedLabels);
            if (!detectedLabels.equals(config.classNames)) {
                log.error("Detected folder labels {} differ from config.classNames {}", detectedLabels, config.classNames);
                System.exit(314);
            }
        }

        log.info("Loading pre-trained SqueezeNet weights from ImageNet...");
        SqueezeNet zooModel = SqueezeNet.builder().build();
        ComputationGraph pretrainedNet = zooModel.initPretrained(PretrainedType.IMAGENET);
        log.info(pretrainedNet.summary());

        log.info("Configuring transfer learning...");
        FineTuneConfiguration fineTuneConf = new FineTuneConfiguration.Builder()
                .updater(new Adam(config.learningRate))
                .seed(config.seed)
                .build();

        log.info("Building ComputationGraph...");
        ComputationGraph model = new TransferLearning.GraphBuilder(pretrainedNet)
                .fineTuneConfiguration(fineTuneConf)
                .setFeatureExtractor("fire7_concat")
                .removeVertexAndConnections("conv10")
                .removeVertexAndConnections("relu10")
                .removeVertexAndConnections("global_average_pooling2d_5")
                .removeVertexAndConnections("loss")
                .addLayer("gap", new GlobalPoolingLayer.Builder(PoolingType.AVG).build(), "drop9")
                .addLayer("predictions",
                        new OutputLayer.Builder(LossFunctions.LossFunction.NEGATIVELOGLIKELIHOOD)
                                .nIn(512)
                                .nOut(config.classNames.size())
                                .weightInit(org.deeplearning4j.nn.weights.WeightInit.XAVIER)
                                .activation(Activation.SOFTMAX)
                                .build(),
                        "gap")
                .setOutputs("predictions")
                .build();

        log.info("Initializing TransferLearningHelper at fire7_concat...");
        TransferLearningHelper helper = new TransferLearningHelper(model, "fire7_concat");
        ComputationGraph unfrozenModel = helper.unfrozenGraph();
        log.info("Unfrozen tail summary:\n{}", unfrozenModel.summary());

        Path cacheRoot = Path.of(config.modelSavePath, "featurized_cache");
        File trainCacheDir = cacheRoot.resolve("train").toFile();
        File valCacheDir = cacheRoot.resolve("val").toFile();
        File testCacheDir = cacheRoot.resolve("test").toFile();
        Files.createDirectories(trainCacheDir.toPath());
        Files.createDirectories(valCacheDir.toPath());
        Files.createDirectories(testCacheDir.toPath());

        long totalFiles = splits[0].length() + splits[1].length() + splits[2].length();
        String cacheSignature = config.dataPath
                + "|seed=" + config.seed
                + "|size=" + config.imageHeight + "x" + config.imageWidth + "x" + config.channels
                + "|classes=" + String.join(",", config.classNames)
                + "|totalFiles=" + totalFiles;

        Instant featurizeStartTime = Instant.now();
        logMemory();
        featurizeSplitToDisk(helper, splits[0], trainCacheDir, trainTransforms, config.batchSize, config, "train", cacheSignature + "|mode=clean+crop5_grey50");
        logMemory();
        featurizeSplitToDisk(helper, splits[1], valCacheDir, Collections.singletonList(null), config.batchSizeValidation, config, "val", cacheSignature + "|mode=clean");
        logMemory();
        featurizeSplitToDisk(helper, splits[2], testCacheDir, Collections.singletonList(null), config.batchSizeValidation, config, "test", cacheSignature + "|mode=clean");
        logMemory();
        log.info("featurizeSplitToDisk function calls took {} hours to complete", ((float) (Duration.between(featurizeStartTime, Instant.now()).toMillis()) / 1000 / 3600));

        // Release references to helper and run GC so frozen-prefix CUDA buffers are reclaimed before training
        helper = null;
        System.gc();

        // Attach runtime spatial flip + 90-degree rotation ONLY to the training iterator before async prefetching
        FileDataSetIterator fileTrainIterator = new FileDataSetIterator(trainCacheDir, false, new Random(config.seed), config.batchSize, "bin");
        fileTrainIterator.setPreProcessor(new FeatureSpatialAugmentPreProcessor(config.seed));

        AsyncDataSetIterator cachedTrainIterator = new AsyncDataSetIterator(fileTrainIterator, 2);
        AsyncDataSetIterator cachedValIterator = new AsyncDataSetIterator(
                new FileDataSetIterator(valCacheDir, false, null, config.batchSizeValidation, "bin"), 2);
        AsyncDataSetIterator cachedTestIterator = new AsyncDataSetIterator(
                new FileDataSetIterator(testCacheDir, false, null, config.batchSizeValidation, "bin"), 2);

        try {
            log.info("Adding listeners to model...");
            unfrozenModel.setListeners(
                    new ScoreIterationListener(50),
                    new ProgressEpochListener(Instant.now(), config.epochMax)
            );

            if (config.uiStatsEnabled) {
                log.info("UI Stats enabled - Initializing UIServer...");
                UIServer uiServer = UIServer.getInstance();
                StatsStorage statsStorage = new FileStatsStorage(new File(config.modelSavePath, "training_stats.dl4j"));
                uiServer.attach(statsStorage);
                unfrozenModel.addListeners(new StatsListener(statsStorage));
            }

            log.info("Configuring Early Stopping...");
            EarlyStoppingConfiguration<ComputationGraph> esConf = new EarlyStoppingConfiguration.Builder<ComputationGraph>()
                    .epochTerminationConditions(
                            new MaxEpochsTerminationCondition(config.epochMax),
                            new ScoreImprovementEpochTerminationCondition(config.epochEarlyStop)
                    )
                    .scoreCalculator(new DataSetLossCalculator(cachedValIterator, true))
                    .evaluateEveryNEpochs(1)
                    .modelSaver(new LocalFileGraphSaver(modelCheckpointPath))
                    .build();

            EarlyStoppingGraphTrainer trainer = new EarlyStoppingGraphTrainer(esConf, unfrozenModel, cachedTrainIterator);

            log.info("Starting featurized training...");
            EarlyStoppingResult<ComputationGraph> result = trainer.fit();

            ComputationGraph bestUnfrozenModel = result.getBestModel() != null ? result.getBestModel() : unfrozenModel;
            log.info("Training complete! Termination reason: {} | Total epochs: {} | Best epoch: {} | Best val score: {}",
                    result.getTerminationReason(), result.getTotalEpochs(), result.getBestModelEpoch(), result.getBestModelScore());

            log.info("Evaluating best model on cached test set...");
            cachedTestIterator.reset();
            Evaluation eval = new Evaluation(config.classNames);
            bestUnfrozenModel.doEvaluation(cachedTestIterator, eval);
            log.info(eval.stats());

            // Copy best tail weights back into the full end-to-end model for raw-image inference
            for (Layer trainedLayer : bestUnfrozenModel.getLayers()) {
                if (trainedLayer.numParams() > 0) {
                    String layerName = trainedLayer.conf().getLayer().getLayerName();
                    model.getLayer(layerName).setParams(trainedLayer.params().dup());
                }
            }

            File modelFile = new File(modelFileName);
            model.save(modelFile, true);
            log.info("Full end-to-end model exported to: {}", modelFile.getAbsolutePath());
        } finally {
            cachedTrainIterator.shutdown();
            cachedValIterator.shutdown();
            cachedTestIterator.shutdown();
        }
    }

    private void featurizeSplitToDisk(TransferLearningHelper helper,
                                      InputSplit split,
                                      File outputDir,
                                      List<ImageTransform> transforms,
                                      int batchSize,
                                      OcclupanIDConfig config,
                                      String splitName,
                                      String expectedSignature) throws IOException {
        Path doneMarker = outputDir.toPath().resolve("featurize.done");

        if (Files.exists(doneMarker) && expectedSignature.equals(Files.readString(doneMarker).trim())) {
            log.info("Valid cache marker found in {}, skipping featurization for '{}'.", outputDir, splitName);
            return;
        }

        // Remove any incomplete or stale .bin files before regenerating
        File[] staleFiles = outputDir.listFiles((dir, name) -> name.endsWith(".bin"));
        if (staleFiles != null) {
            for (File f : staleFiles) {
                f.delete();
            }
        }

        log.info("Featurizing '{}' split ({} deterministic pass(es)) into {}...", splitName, transforms.size(), outputDir);
        DataNormalization scaler = new VGG16ImagePreProcessor();
        ParentPathLabelGenerator labelMaker = new ParentPathLabelGenerator();
        int batchIndex = 0;

        for (ImageTransform transform : transforms) {
            try (ImageRecordReader reader = new ImageRecordReader(config.imageHeight, config.imageWidth, config.channels, labelMaker)) {
                reader.initialize(split, transform);
                DataSetIterator sourceIterator = new RecordReaderDataSetIterator(reader, batchSize, 1, config.classNames.size());
                sourceIterator.setPreProcessor(scaler);

                while (sourceIterator.hasNext()) {
                    DataSet rawBatch = sourceIterator.next();
                    DataSet featurizedBatch = helper.featurize(rawBatch);
                    File outFile = new File(outputDir, String.format("%s_batch_%05d.bin", splitName, batchIndex++));
                    featurizedBatch.save(outFile);
                    logMemory();
                }
            }
        }

        Files.writeString(doneMarker, expectedSignature);
        log.info("Saved {} featurized batch files for '{}'.", batchIndex, splitName);
    }

    public void logMemory() {
        long usedHeapMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024 * 1024);
        long rssMb = org.bytedeco.javacpp.Pointer.physicalBytes() / (1024 * 1024);
        log.info("Memory usage -> JVM Heap: {} MB | Process RSS: {} MB", usedHeapMb, rssMb);
    }
}
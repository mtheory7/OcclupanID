package com.mtheory7.processor;

import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.api.ops.impl.transforms.custom.Reverse;
import org.nd4j.linalg.dataset.api.DataSet;
import org.nd4j.linalg.dataset.api.DataSetPreProcessor;
import org.nd4j.linalg.factory.Nd4j;

import java.util.SplittableRandom;

/**
 * Applies runtime spatial augmentation (50% horizontal flip and 50% 90-degree rotation)
 * directly to cached 4D fire7_concat feature maps [N, 384, H, W] on each training batch.
 */
public class  FeatureSpatialAugmentPreProcessor implements DataSetPreProcessor {
    private final SplittableRandom rng;

    public FeatureSpatialAugmentPreProcessor(long seed) {
        this.rng = new SplittableRandom(seed);
    }

    @Override
    public void preProcess(DataSet toPreProcess) {
        INDArray features = toPreProcess.getFeatures();

        // 50% horizontal flip along width (dim 3) — matches FlipImageTransform(1)
        if (rng.nextBoolean()) {
            features = Nd4j.exec(new Reverse(features, 3))[0];
        }

        // 50% 90-degree clockwise rotation — matches RotateImageTransform(90)
        if (rng.nextBoolean()) {
            features = Nd4j.exec(new Reverse(features.permute(0, 1, 3, 2).dup(), 3))[0];
        }

        toPreProcess.setFeatures(features);
    }
}
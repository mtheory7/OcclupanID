package com.mtheory7.utils;

import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.opencv.opencv_core.Mat;
import org.datavec.image.data.ImageWritable;
import org.datavec.image.transform.BaseImageTransform;

import java.util.Random;

public class BrightnessContrastTransform extends BaseImageTransform<Mat> {
    private final double contrastDelta;
    private final double brightnessDelta;

    /**
     * @param random          RNG instance for reproducible augmentation
     * @param contrastDelta   Max fractional contrast shift (e.g., 0.25 -> alpha in [0.75, 1.25])
     * @param brightnessDelta Max additive brightness shift in [0, 255] pixel units (e.g., 35.0 -> beta in [-35, +35])
     */
    public BrightnessContrastTransform(Random random, double contrastDelta, double brightnessDelta) {
        super(random);
        this.contrastDelta = contrastDelta;
        this.brightnessDelta = brightnessDelta;
        this.converter = new OpenCVFrameConverter.ToMat();
    }

    @Override
    protected ImageWritable doTransform(ImageWritable image, Random random) {
        if (image == null) {
            return null;
        }
        Random rng = (random != null) ? random : this.random;
        if (rng == null) {
            rng = new Random();
        }

        double alpha = 1.0 + ((rng.nextDouble() * 2.0 - 1.0) * contrastDelta);
        double beta = (rng.nextDouble() * 2.0 - 1.0) * brightnessDelta;

        Mat src = converter.convert(image.getFrame());
        Mat dst = new Mat();
        // OpenCV convertTo automatically saturates/clamps 8-bit channels to [0, 255]
        src.convertTo(dst, -1, alpha, beta);

        return new ImageWritable(converter.convert(dst));
    }
}
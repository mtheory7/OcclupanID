package com.mtheory7.utils;

import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.opencv.opencv_core.Mat;
import org.datavec.image.data.ImageWritable;
import org.datavec.image.transform.BaseImageTransform;

import java.util.Random;

import static org.bytedeco.opencv.global.opencv_core.BORDER_REPLICATE;
import static org.bytedeco.opencv.global.opencv_core.copyMakeBorder;

public class SquarePadTransform extends BaseImageTransform<Mat> {
    private final int maxPadPerSide;

    /**
     * Pads all four sides equally by a random value in [1, maxPadPerSide] using BORDER_REPLICATE,
     * preserving a 1:1 square aspect ratio and keeping the original image centered.
     *
     * @param random        RNG instance for reproducible augmentation
     * @param maxPadPerSide Maximum padding in pixels applied to each side (e.g., 56 -> up to 336x336 from 224x224)
     */
    public SquarePadTransform(Random random, int maxPadPerSide) {
        super(random);
        this.maxPadPerSide = maxPadPerSide;
        this.converter = new OpenCVFrameConverter.ToMat();
    }

    @Override
    protected ImageWritable doTransform(ImageWritable image, Random random) {
        if (image == null || maxPadPerSide <= 0) {
            return image;
        }
        Random rng = (random != null) ? random : this.random;
        if (rng == null) {
            rng = new Random();
        }

        int pad = 1 + rng.nextInt(maxPadPerSide);

        Mat src = converter.convert(image.getFrame());
        Mat dst = new Mat();
        copyMakeBorder(src, dst, pad, pad, pad, pad, BORDER_REPLICATE);

        return new ImageWritable(converter.convert(dst));
    }
}
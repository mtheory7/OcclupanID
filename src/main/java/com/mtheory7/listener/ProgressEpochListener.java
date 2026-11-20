package com.mtheory7.listener;

import org.deeplearning4j.nn.api.Model;
import org.deeplearning4j.optimize.api.BaseTrainingListener;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.time.Duration;
import java.time.Instant;

public class ProgressEpochListener extends BaseTrainingListener {
    protected static final Logger log = LoggerFactory.getLogger(ProgressEpochListener.class);

    public int currentEpoch = 1;
    private final int maxEpoch;
    private final Instant trainingStartTime;

    public ProgressEpochListener(Instant trainingStartTime, int maxEpoch) {
        log.info("Initialized ProgressEpochListener...");
        this.trainingStartTime = trainingStartTime;
        this.maxEpoch = maxEpoch;
    }

    @Override
    public void onEpochEnd(Model model) {
        float percentage = (((float) currentEpoch / maxEpoch) * 100);
        float totalHours = ((float) (Duration.between(trainingStartTime, Instant.now()).toMillis()) / 1000 / (currentEpoch) * maxEpoch) / 3600;
        float elapsedHours = (float) (Duration.between(trainingStartTime, Instant.now()).toMillis()) / 1000 / 3600;
        float averageEpochTime = ((float) (Duration.between(trainingStartTime, Instant.now()).toMillis()) / 60000) / currentEpoch;
        log.info("{}% complete - Hours remaining to max epoch (est): {} - Average epoch duration: {} minutes", percentage, (totalHours - elapsedHours), averageEpochTime);
        logMemory();
        currentEpoch++;
    }

    public void logMemory() {
        long usedHeapMb = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024 * 1024);
        long rssMb = org.bytedeco.javacpp.Pointer.physicalBytes() / (1024 * 1024);
        log.info("Memory usage -> JVM Heap: {} MB | Process RSS: {} MB", usedHeapMb, rssMb);
    }
}
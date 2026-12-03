# CMP AVSR — late fusion only

One deployed method: global 2D DCT visual features + MFCC acoustic features, two MLP classifiers, weighted log-score late fusion. No shape, hybrid, block DCT, early fusion or alternative deployment modes. DCT counts 10/21/36 and fusion weights 0.1–0.9 are parameter optimisation experiments, not runtime options. Noise augmentation is the only noise compensation technique. A clean-trained audio control is retained only for offline evaluation.

## Setup
On your personal computer use Anaconda Prompt:

    conda create -n avsr python=3.11 spyder -y
    conda activate avsr
    conda install -c conda-forge ffmpeg -y
    cd PATH_TO_AVSR_Split_Dataset
    python -m pip install -r requirements.txt
    spyder

On UEA lab PCs use the supplied environment; ask staff about missing dependencies rather than modifying read-only environments.

## Data
Copy your 20 spoken-name folders directly into `data/recordings/`. Each folder contains the available independent clips of the same name spoken by the same speaker. Filenames can be arbitrary and can repeat across folders. Folder names (trimmed and case-folded) are the labels.

    data/recordings/
        David/
            01.mp4
            02.mp4
            ...
            20.mp4
        John/
            01.mp4
            ...
            20.mp4
        ... (20 spoken-name folders total)

Use the existing recordings. Empty folders and classes with fewer than three videos are excluded and listed in results/dataset_inventory.csv. At least two eligible classes are required. Each eligible class is split approximately 60/20/20 with at least one clip per split. Fewer than 20 classes does not satisfy the full assessment vocabulary requirement. Run `00_prepare_dataset.py` to create physical copies in:

    data/prepared/training/<name>/      approximately 60% per name
    data/prepared/validation/<name>/     approximately 20% per name
    data/prepared/testing/<name>/        approximately 20% per name
    data/prepared/split_manifest.csv

The original recordings remain unchanged. The preparation step uses a deterministic per-class shuffle (seed 42) and rejects byte-identical files even across labels. It validates copies against SHA-256 hashes. Re-running verifies the existing split without moving files or reshuffling. If data changes, move the entire `data/prepared` directory outside the project and rerun preparation, then retrain. Do not manually copy training clips into testing. Duplicate utterances encoded differently cannot be detected by the hash check; ensure recordings are independent. Embedded audio is always extracted by FFmpeg. There is no WAV sidecar input. Allow disk space for a second copy of the included videos.

## Run order in Spyder (F5)
0. 09_setup_landmarks.py: download and verify the official model once (internet required).
1. 00_prepare_dataset.py: create and verify physical training, validation and testing folders.
2. 00_preview_video.py: check mouth crop, Q exits.
3. 01_inspect_dataset.py: inspect results/dataset_quality.csv and figures/roi_preview*.png; fix failures before training.
4. 04_visualise_dct.py: view DCT reconstruction on an actual image. Close plot when finished.
5. 02_train_evaluate.py: train and evaluate. This is the only training script. Retraining is mandatory: previous Haar-based joblib models are incompatible.
6. 03_predict_video.py: optional offline prediction on a clip from data/prepared/testing or a new recording.
7. 08_check_devices.py: check camera and microphone.
8. 07_live_avsr.py: click camera window, SPACE to start, pronounce one name, SPACE to stop, read final prediction. Q exits, R resets. Five-second automatic stop. Change CAMERA_INDEX or MIC_DEVICE only if needed.

## Method
Official model: https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
If the lab blocks downloads, obtain this file on your own PC and copy it to assets/face_landmarker.task. The model runs locally.
MediaPipe Face Landmarker (478 points, synchronous IMAGE mode on every frame); 40 inner/outer lip points define a padded square ROI. No guessed fallback. Landmark coordinates are used for localisation only, not as classifier features. Greyscale 32×32, histogram equalisation, custom orthonormal 2D DCT, zigzag low-frequency coefficients. Audio 16 kHz mono, 25 ms Hann window, 10 ms hop, 13 MFCC + 13 derivatives. Each modality is independently interpolated to 12 temporal bins. Physical stratified 60/20/20 clip-level split, seed 42; training uses verified split directories. StandardScaler fitted only on training inputs, MLP 96/48 hidden units. Select DCT count using clean validation accuracy. Audio training uses clean + white/pink/hum corruption at 20,10,0,-5 dB. A clean-trained audio control measures the effect of augmentation. Select one interior fusion weight by mean validation accuracy across clean/noisy conditions. Both models use identical encoded class order. Late fusion = lambda log(Paudio) + (1-lambda) log(Pvisual). Held-out test is not used for selection. White/pink test conditions repeat three seeds, hum deterministic once. Report accuracy and macro F1. Live uses the exact selected visual classifier and augmented acoustic classifier, not the control.

## Outputs
models/late_fusion.joblib; results/split_manifest.csv, visual_ablation_validation.csv, fusion_weight_validation.csv, accuracy_by_noise.csv, experiment_summary.json; figures/visual_comparison.png, cm_audio_only.png, cm_visual_only.png, cm_late_fusion.png, accuracy_vs_snr_*.png, dct_reconstruction.png.

## Limitations
One speaker and closed vocabulary; unknown words may be misclassified. Webcam hardware timestamps approximate; use similar framing, pacing and lighting to training. Landmark detection failures and silence are rejected. This is isolated-word recognition, not continuous speech. Simulated noise is not a measured real-room SNR. Audio-only/visual-only and clean-trained control are evaluation baselines, not alternative live modes. No real data or actual scores supplied. Restrict private recording access and declare permitted AI assistance according to the brief. A grade cannot be guaranteed; simplifying feature families reduces breadth compared with the previous project. Explain the decision and DCT optimisation with real results.

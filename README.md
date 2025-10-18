<div align="center">

<h2 style="border-bottom: 1px solid lightgray;">ISTTM: EEG-based Visualization via Improved Spatio-Temporal Thought Mapper and Prototype-Guided Diffusion</h2>
<p>This is the official implementation of the paper "EEG-based Visualization of Brain Perceived Stimulation Images".</p>

</div>

<div align="center">
<img src="ISTTM.jpg" alt="ISTTM Framework" style="width: 90%;"/>





<em>Overview of our proposed two-stage framework: (1) semantic encoding based on ISTTM; (2) structure-guided visualization based on prototype retrieval.</em>
</div>

Core Features

ISTTM Encoder: An Improved Spatio-Temporal Thought Mapper that incorporates a late temporal window branch and an adaptive temporal weighting mechanism to significantly enhance the accuracy of high-level semantic decoding from EEG signals.

Prototype-Guided Generation: Overcomes the instability of decoding low-level features by retrieving semantically relevant visual prototypes from the training set to serve as structural priors, drastically improving the structural fidelity of the generated images.

End-to-End Scripts: Provides a complete pipeline in Python scripts for data preprocessing, model training, image generation, and quantitative evaluation, ensuring high reproducibility.

<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Environment Setup</h2>

We recommend using Conda to manage the environment. You can quickly create and activate the required environment by running the following commands:

# Create the environment from the .yml file
conda env create -f environment.yml

# Activate the environment
conda activate BCI

# Install additional dependencies
pip install wandb einops open_clip_torch
pip install transformers==4.28.0.dev0
pip install diffusers==0.24.0
pip install braindecode==0.8.1


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Quick Start: Training and Evaluation</h2>

To reproduce the results from our paper, please first download the preprocessed data from Hugging Face.

Stage 1: High-Level Semantic Retrieval

This task is designed to train and validate the high-level semantic decoding capabilities of the ISTTM encoder.

cd Retrieval/

# Train and evaluate the retrieval performance of the ISTTM encoder
# The --logger flag enables WandB logging
python ISTTM_retrieval.py --logger --gpu cuda:0 --output_dir ./outputs/contrast


Stage 2: Prototype-Guided Image Reconstruction

This is a three-step process. All relevant scripts are located in the Generation/ directory.

Step 1: Build the Prototype Library (One-time setup)

Before performing image reconstruction, you need to build a prototype library of high-level semantics (CLIP Keys) and low-level structures (VAE Values) from the training set.

cd Generation/

# Generate CLIP Keys (high-level semantics)
python build_prototype_library_keys.py

# Generate VAE Latent Values (low-level structures)
python build_prototype_library_values.py


After successful execution, two files will be created in the Generation/ directory: prototypical_clip_features_train.pt and prototypical_latents_train.pt.

Step 2: Train the Reconstruction Model and Generate Images

Our ISTTM_guided_reconstruction.py script integrates ISTTM model training, Diffusion Prior training, and the final image generation into a single pipeline. It will leverage the pre-trained ISTTM weights from Stage 1 and the prototype library from Step 1.

Note: Before running, please make sure to update the path to your pre-trained ISTTM model (best_model.pth) inside the script.

cd Generation/

# Run the complete guided reconstruction pipeline (e.g., for sub-08)
# This script will first train the necessary models and then generate images
python ISTTM_guided_reconstruction.py --subjects sub-08 --gpu cuda:0


This script may take a long time to run. Upon completion, the generated images will be saved in a timestamped output directory (e.g., output_combined_xxxxxxxx_xxxxxx/generated_imgs/sub-08/).

Step 3: Evaluate Reconstruction Quality

We provide separate scripts to quantitatively evaluate the quality of the generated images.

cd Generation/

# Evaluate our guided reconstruction model (for sub-08)
# The --recon_dir argument must point to the directory of images generated in Step 2
python evaluate_guided_reconstruction_sub8.py --recon_dir /path/to/your/generated_imgs/sub-08

# (Optional) Evaluate the ATMS baseline model's reconstruction results
python evaluate_atms_baseline.py --recon_dir /path/to/atms_generated_imgs/sub-08

# (Optional) Evaluate the quality of the retrieved low-level semantic priors
python evaluate_retrieved_prior_sub8.py


<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Data Availability</h2>

We provide the preprocessed EEG and MEG data, along with the original images used in our paper, on Hugging Face. You can also download the data from the original sources:

THINGS-EEG dataset: osf.io

THINGS-MEG dataset: OpenNEURO

<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Acknowledgements</h2>

Parts of our code are inspired by the excellent work in MindEye and MindEye2. We thank the authors for their contributions to the community. We also thank the creators of the THINGS-EEG and THINGS-MEG datasets.

<h2 style="border-bottom: 1px solid lightgray; margin-bottom: 5px;">Citation</h2>

If you find our work useful in your research, please consider citing our paper:

@article{zhang2025eeg,
  title={EEG-based Visualization of Brain Perceived Stimulation Images},
  author={Zhang, Wuxia and Zhang, Xiaoyan and Jiang, Jianmin and ...},
  journal={Neurocomputing},
  year={2025}
}

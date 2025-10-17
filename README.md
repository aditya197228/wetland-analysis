Quantum-Inspired Wetland Classification

This project applies quantum-inspired computing concepts to satellite image analysis for identifying different types of wetlands. Using Sentinel-2 imagery, the system classifies regions into categories such as water, vegetation, and wetlands, providing insights into environmental patterns.

Description

The pipeline processes Sentinel-2 satellite data, calculates key indices like NDVI and NDWI, and applies superpixel segmentation to divide the image into meaningful regions. Quantum-inspired fusion techniques combine spectral and spatial information to improve classification accuracy.

Key Features

Processes Sentinel-2 bands at 10m and 20m resolution

Quantum-inspired data fusion for improved spectral analysis

Superpixel segmentation (SLIC) for accurate region grouping

NDVI and NDWI computation to detect vegetation and water bodies

Generates color-coded classification maps

Built With

Python

Libraries: rasterio, numpy, matplotlib, scikit-image, scipy

Concepts: Quantum-inspired computation, NDVI/NDWI, segmentation, data fusion

How to Use

Clone the repository:

git clone https://github.com/aditya197228/quantum_wetland_classification.git


Install the dependencies:

pip install rasterio numpy matplotlib scikit-image scipy


Set your Sentinel-2 dataset path in the script.

Run the script:

python wetland_classification.py


The output is a classified map highlighting water, wetlands, vegetation, and urban or bare regions.

Purpose

This project demonstrates how quantum-inspired ideas can enhance environmental monitoring and satellite-based land classification, integrating machine learning, remote sensing, and innovative algorithms for practical applications in wetland mapping.

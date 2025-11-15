# Amazon ML Challenge Project

## Project Overview
This project was developed as part of the Amazon ML Challenge, focusing on building an advanced machine learning solution for predictive modeling. The solution leverages state-of-the-art natural language processing and gradient boosting techniques to achieve high accuracy in the competition's specific task.

## Approach

The solution implements a sophisticated ensemble approach combining:

1. **DeBERTa Fine-tuning**: Utilizes the powerful `microsoft/deberta-v3-base` model for feature extraction and initial predictions
2. **5-Fold Cross-Validation**: Ensures robust model evaluation and reduces overfitting
3. **Meta-Feature Engineering**: Creates additional features to capture complex patterns
4. **GBDT Stacking**: Uses LightGBM as a meta-learner to combine predictions and improve overall performance

## Technical Stack

- **Language**: Python 3.8+
- **Machine Learning Framework**: PyTorch 2.6.0
- **Transformer Model**: DeBERTa-v3-base
- **Gradient Boosting**: LightGBM
- **Other Key Libraries**:
  - Transformers 4.40.1
  - NumPy
  - Pandas
  - Scikit-learn
  - tqdm
  - rich

## Setup and Installation

1. Clone this repository:
   ```bash
   git clone <repository-url>
   cd <repository-directory>
   ```

2. Create and activate a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```
   
   Note: The project requires CUDA-compatible GPUs for efficient training.

## Project Structure

```
.
├── practice-15 (1).ipynb    # Main Jupyter notebook with the complete solution
├── README.md               # This file
└── requirements.txt        # Python dependencies
```

## Usage

1. Open the Jupyter notebook:
   ```bash
   jupyter notebook "practice-15 (1).ipynb"
   ```

2. Run the notebook cells sequentially to:
   - Install and import required libraries
   - Load and preprocess the data
   - Perform 5-fold cross-validation with DeBERTa fine-tuning
   - Generate meta-features
   - Train the LightGBM stacking model
   - Generate final predictions

## Model Training

The training process involves:
1. Data loading and preprocessing
2. 5-fold cross-validation with DeBERTa fine-tuning
3. Meta-feature generation
4. LightGBM model training on the meta-features
5. Final prediction generation

## Performance

The model achieves the following performance metrics:
- Training Loss: ~0.35 (after 3 epochs)
- Validation SMAPE: ~49.97

## Hardware Requirements

- GPU: NVIDIA Tesla T4 or better (2 GPUs recommended for faster training)
- RAM: 16GB minimum, 32GB recommended
- Disk Space: At least 10GB free space for datasets and models

## Contributing

Feel free to submit issues and enhancement requests. Pull requests are welcome!

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Amazon for hosting the ML Challenge
- Microsoft Research for the DeBERTa model
- Kaggle community for valuable insights and discussions

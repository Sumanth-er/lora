# 1. Setup (once)
pip install -r requirements.txt

# 2. Test model (before fine-tuning)
python test.py

# 3. Create training_data.json (your invoices)

# 4. Fine-tune (creates adapter)
python finetune.py

# 5. Test with adapter
python test.py



fine_tuning_protein/
├── test.py                    # Test your model/adapter
├── finetune.py                # Fine-tune and create adapter
├── requirements.txt           # Dependencies
├── modeldl.py                 # Download model
├── fine_tuning_protein-dataset.ipynb  # Original notebook
└── training_data.json         # Your training data (create this)
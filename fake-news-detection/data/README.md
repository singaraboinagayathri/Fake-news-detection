# Dataset

This project uses the **Fake and Real News Dataset** (44,898 articles): `Fake.csv` (about 23,481 articles) and `True.csv` (about 21,417 articles). Each file has the columns `title`, `text`, `subject` and `date`.

1. Download it from Kaggle: search for **"Fake and Real News Dataset"** (the ISOT dataset), or use the Kaggle CLI:
   ```bash
   kaggle datasets download -d clmentbisaillon/fake-and-real-news-dataset
   unzip fake-and-real-news-dataset.zip -d data/
   ```
2. Make sure `Fake.csv` and `True.csv` are directly inside this `data/` folder.

The CSV files are in `.gitignore` and are not committed to the repository.

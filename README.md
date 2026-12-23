# Rent prediction in Tunisia

Collects apartment listings from nine Tunisian governorates and estimates the monthly rent from the number of rooms, bathrooms, surface and governorate.

## Results

1,978 listings collected, 1,058 left after removing duplicates and impossible values (one listing had 750 rooms). Average over 5-fold cross-validation:

| Model | R² | Mean absolute error |
|---|---|---|
| Always the mean (baseline) | -0.01 | 283 TND |
| **Linear regression** | **0.27** | **243 TND** |
| Random forest | 0.24 | 245 TND |

**What this shows.** Surface and governorate explain only part of the rent. The listings do not say which district the apartment is in, whether it is furnished, or its condition. A more complex model does not help: better data would.

## Run it

```bash
pip install -r requirements.txt
python app.py    # compare the models and print examples
python data.py   # optional: collect the listings again
```

| File | Role |
|---|---|
| `data.py` | scraping with Requests and BeautifulSoup |
| `app.py` | cleaning, model comparison, predictions |
| `annonces_appartements.csv` | collected data |

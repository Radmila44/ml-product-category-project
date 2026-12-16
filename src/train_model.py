import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
import joblib
 
df = pd.read_csv("data/products.csv")

# Čišćenje razmaka u nazivima kolona
df.columns = df.columns.str.replace("_"," ").str.strip().str.replace(" ","_")
 
# 1. Uklanjanje redova gdje nedostaje Product_Title ili Category_Label
df = df.dropna(subset=["Product_Title", "Category_Label"]).copy()

# 2. Čišćenje teksta i kategorija od viška razmaka
df["Product_Title"] = df["Product_Title"].astype(str).str.strip()
df["Category_Label"] = df["Category_Label"].astype(str).str.strip()
df = df[(df["Product_Title"] != "") & (df["Category_Label"] != "")].copy()

# 3. Standardizacija nekonzistentnih naziva kategorija (jednina -> množina)
category_mapping = {
    "Mobile Phone": "Mobile Phones",
    "CPU": "CPUs",
    "fridge": "Fridges",
    "Fridge": "Fridges"
}
df["Category_Label"] = df["Category_Label"].replace(category_mapping)

# Odbacivanje rijetkih klasa (< 10 primjera) za stabilan stratify split
class_counts = df["Category_Label"].value_counts()
valid_classes = class_counts[class_counts >= 10].index
df = df[df["Category_Label"].isin(valid_classes)].copy()

# Odbacivanje neinformativnih kolona
cols_to_drop = [
    "product_ID", "Merchant_ID", "Product_Code",
    "Number_of_Views", "Merchant_Rating", "Listing_Date"
]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns]).copy()

 # Inženjering karakteristika (kreiranje dodatnih numeričkih kolona)
def extract_features(dataframe):
    data = dataframe.copy()
    titles = data["Product_Title"].astype(str)
    data["title_char_len"] = titles.str.len()
    data["title_word_count"] = titles.str.split().str.len()
    data["digit_count"] = titles.apply(lambda x: sum(c.isdigit() for c in x))
    data["has_dimensions_or_specs"] = titles.str.contains(
        r"\b\d+(?:gb|mp|w|l|inch|in|cm|hz|mm|ghz)\b", case=False, regex=True
    ).astype(int)
    return data

df = extract_features(df)

# Definisanje ulaznih karakteristika (X) i ciljne promjenljive (y)
feature_cols = [
    "Product_Title",
    "title_char_len",
    "title_word_count",
    "digit_count",
    "has_dimensions_or_specs",
]
num_cols = [
    "title_char_len",
    "title_word_count",
    "digit_count",
    "has_dimensions_or_specs",
]

X = df[feature_cols]
y = df["Category_Label"]

# Definisanje pretprocesiranja: TF-IDF za tekst i MinMaxScaler za numeričke kolone
preprocessor = ColumnTransformer(
    transformers=[
        ("text", TfidfVectorizer(ngram_range=(1, 2), max_features=15000, sublinear_tf=True), "Product_Title"),
        ("num", MinMaxScaler(), num_cols),
    ]
)

# Kreiranje finalnog Pipeline-a (usklađeno sa sveskom)
pipe = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LinearSVC(random_state=42))
])

# Treniranje finalnog modela na kompletnom očišćenom skupu podataka 
pipe.fit(X, y)
 
joblib.dump(pipe, "model/product_category_model.pkl")
 
print("Model je uspješno istreniran i sačuvan kao 'product_category_model.pkl'")

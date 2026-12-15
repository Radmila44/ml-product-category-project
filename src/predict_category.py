import joblib
import pandas as pd
 
# Funkcija za inženjering karakteristika (identična kao u train_model.py)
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

# Učitavanje sačuvanog modela
model = joblib.load("model/product_category_model.pkl")

print("Model je uspješno učitan!")
print("Unesite 'exit' u bilo kojem trenutku za prekid rada.\n")

while True:
    product_title = input("Unesite naziv proizvoda: ")
    if product_title.lower() == "exit":
        print("Izlazak iz programa...")
        break

    # Čišćenje viška razmaka (isto kao pri treniranju modela)
    clean_title = product_title.strip()

    # Kreiranje DataFrame-a od korisničkog unosa
    raw_input = pd.DataFrame([{
        "Product_Title": clean_title
    }])

    # Dodavanje numeričkih karakteristika pomoću funkcije
    user_input = extract_features(raw_input)

    # Predikcija kategorije proizvoda
    prediction = model.predict(user_input)[0]
    print(f"Predviđena kategorija: {prediction}\n" + "-" * 40)

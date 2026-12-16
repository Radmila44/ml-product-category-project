# ml-product-category-project
Predikcija kategorije proizvoda na osnovu naslova

Projekat iz mašinskog učenja čiji je cilj automatska klasifikacija proizvoda u jednu od 10 kategorija na osnovu njihovog naziva (Product_Title). Rješenje je osmišljeno za sisteme online trgovine radi ubrzavanja unosa novih artikala i smanjenja mogućnosti ljudske greške.

Struktura projekta

```text
ml-product-category-project/
├── data/
│ └── products.csv # Očišćen i standardizovan skup podataka
├── model/
│ └── product_category_model.pkl # Sačuvani finalni Linear SVC pipeline (1,71 MB)
├── notebook/
│ └── product_category_analysis.ipynb # Analiza, poređenje modela i evaluacija
├── src/
│ ├── train_model.py # Skripta za treniranje i čuvanje finalnog modela
│ └── predict_category.py # Skripta za interaktivnu predikciju u terminalu
└── README.md # Dokumentacija projekta
```

Pregled metodologije

1. Čišćenje i priprema podataka

• Uklonjeni su zapisi sa nedostajućim vrijednostima u kolonama Product_Title i Category_Label (konačan skup sadrži 35.096 čistih zapisa).
• Izvršena je standardizacija nekonzistentnih naziva ciljnih kategorija spajanjem jednine i množine (Mobile Phone → Mobile Phones, CPU → CPUs, fridge / Fridge → Fridges), čime je definisano 10 ujednačenih kategorija: Fridge Freezers, Mobile Phones, Washing Machines, CPUs, Fridges, TVs, Dishwashers, Digital Cameras, Microwaves, Freezers.
• Uklonjene su kolone (product_ID, Merchant_ID, Product_Code, Number_of_Views, Merchant_Rating, Listing_Date) kako bi se osiguralo da se predikcija vrši isključivo na osnovu naziva artikla.

2. Inženjering karakteristika

Pored tekstualne obrade naslova putem TF-IDF vektorizacije (ngram_range=(1, 2), max_features=15000, sublinear_tf=True), iz svakog naziva proizvoda izdvojene su 4 dodatne numeričke karakteristike skalirane pomoću MinMaxScaler-a:
• title_char_len — ukupan broj karaktera u naslovu,
• title_word_count — broj riječi u naslovu,
• digit_count — ukupan broj cifara (hvata oznake modela i kapaciteta),
• has_dimensions_or_specs — binarni indikator prisustva mjernih jedinica (gb, mp, w, l, inch, cm, hz, mm, ghz).

Evaluacija i izbor finalnog modela

U radnoj svesci (product_category_analysis.ipynb) trenirano je i upoređeno 5 klasifikacionih algoritama (stratifikovana podjela 80% trening / 20% test):

Model Accuracy Macro F1-score Veličina sačuvanog modela
Linear SVC (Finalni)
 96,01% 0,9624 1,71 MB
Random Forest
 96,28% 0,9624 102,00 MB
Logistic Regression
 96,02% 0,9614 —
Decision Tree
 94,90% 0,9487 —
Multinomial Naive Bayes
 94,08% 0,9414 —


Zašto je izabran Linear SVC umjesto Random Forest modela?

Praktična predikcija testirana je za oba vodeća algoritma (Random Forest i Linear SVC), pri čemu se Linear SVC pokazao znatno boljim u realnoj primjeni:
1. Bolja preciznost na teškim šiframa modela: Linear SVC uspješno prepoznaje specifične šifre modela i dvodijelne izraze (poput serie 4 ili k20mss15), dok Random Forest kod rijetkih šifri češće griješi.
2. Manje preklapanje srodnih kategorija: Na matrici zabune Linear SVC pravi znatno manje zamjena između kategorija Fridge Freezers i Fridges (61 zamjena naspram 93 kod Random Forest-a).
3. Skoro 60 puta manji fajl: Sačuvani Linear SVC pipeline zauzima svega 1,71 MB u odnosu na 102 MB koliko zauzima Random Forest, što omogućava trenutno učitavanje modela i lako verzionisanje bez prekoračenja GitHub ograničenja.

Rezultati testiranja na realnim i graničnim primjerima


1. Zadati testni proizvodi (poređenje Random Forest vs Linear SVC)


Testni naziv proizvoda|Očekivana kategorija|Random Forest|Linear SVC (Finalni)
iphone 7 32gb gold,4,3,Apple iPhone 7 32GB
 Mobile Phones|✅ Mobile Phones|✅ Mobile Phones
olympus e m10 mark iii geh use silber
 Digital Cameras|✅ Digital Cameras|✅ Digital Cameras
kenwood k20mss15 solo
 Microwaves|❌ TVs|✅ Microwaves
bosch wap28390gb 8kg 1400 spin
 Washing Machines|✅ Washing Machines|✅ Washing Machines
bosch serie 4 kgv39vl31g
 Fridge Freezers|❌ Washing Machines|✅ Fridge Freezers
smeg sbs8004po
 Fridge Freezers|❌ Fridges|❌ Fridges
Ukupno pogođeno
 6 / 6 3 / 6 5 / 6


2. Dodatni granični test primjeri bez ključnih riječi (Linear SVC)


Testni naziv proizvoda|Očekivana kategorija|Predikcija (Linear SVC)
samsung rb31fdrndsa inox
 Fridge Freezers|✅ Fridge Freezers
liebherr k 2330 comfort
 Fridges|✅ Fridges
beko fne1072 no frost
 Freezers|✅ Freezers
bosch smv46kx01e serie 4
 Dishwashers|✅ Dishwashers
canon eos 2000d ef s 18 55mm
 Digital Cameras|✅ Digital Cameras


Uputstvo za instalaciju i pokretanje


1. Kloniranje repozitorija

git clone https://github.com/Radmila44/ml-product-category-project.git

2. Treniranje modela

Pokretanjem skripte train_model.py trenira se finalni LinearSVC pipeline nad podacima iz data/products.csv i snima u model/product_category_model.pkl:

3. Interaktivno testiranje (predict_category.py)

Pokretanjem skripte otvara se interaktivni unos u terminalu gdje možete upisati bilo koji naziv proizvoda i odmah dobiti predviđenu kategoriju (unesite exit za izlaz):
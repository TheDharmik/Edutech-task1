# Task 1: Understanding Dataset & Data Types

## 📌 Internship: Edutech Solution – Data Science Internship

---

## 🎯 Objective
Build a strong foundation in Exploratory Data Analysis (EDA) by understanding the structure, data types, and quality of a real-world dataset.

---

## 📂 Dataset Used
**Titanic Dataset**
- Source: Built-in dataset from the `seaborn` Python library
- File: `titanic.csv`
- Rows: 891 | Columns: 15

---

## 🛠️ Tools & Libraries
- Python 3
- Pandas
- NumPy

---

## 📋 Steps Performed

| Step | Description |
|------|-------------|
| 1 | Loaded the dataset using `pd.read_csv()` |
| 2 | Checked shape and dimensions using `.shape` |
| 3 | Identified data types using `.dtypes` |
| 4 | Used `.info()` to get a full overview |
| 5 | Used `.describe()` for statistical summary |
| 6 | Separated Numerical vs Categorical columns |
| 7 | Checked for missing values using `.isnull().sum()` |
| 8 | Identified unique values in categorical columns |

---


### Dataset Shape
- **891 rows** and **15 columns**

### Numerical Columns (6)
| Column | Type | Category |
|--------|------|----------|
| survived | int | Discrete |
| pclass | int | Discrete |
| age | float | Continuous |
| sibsp | int | Discrete |
| parch | int | Discrete |
| fare | float | Continuous |

### Categorical Columns (9)
`sex`, `embarked`, `class`, `who`, `adult_male`, `deck`, `embark_town`, `alive`, `alone`

### Missing Values
| Column | Missing Count | Missing % |
|--------|---------------|-----------|
| deck | 688 | 77.22% |
| age | 177 | 19.87% |
| embarked | 2 | 0.22% |
| embark_town | 2 | 0.22% |

### Observations
- `deck` has 77% missing values — likely needs to be dropped
- `age` has ~20% missing — can be filled with mean or median
- `survived` is the **target variable** (what we'd predict in ML)
- Most categorical columns have low cardinality (few unique values)




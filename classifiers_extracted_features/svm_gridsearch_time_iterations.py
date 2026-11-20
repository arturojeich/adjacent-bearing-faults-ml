# Random Forest

# Librerias y dependencias
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import itertools
from sklearn import svm
from sklearn.metrics import precision_recall_fscore_support as metric_scores
from sklearn.metrics import confusion_matrix
import random
from sklearn.metrics import precision_score
import pickle
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import precision_recall_fscore_support as metric_scores
from sklearn.metrics import precision_recall_curve, auc
from datetime import datetime
from pathlib import Path
import time
from sklearn.metrics import make_scorer, accuracy_score, roc_auc_score, f1_score, recall_score

start_time = time.time()

# Variables globales
src_dir = './data'

resultados_dir = './resultados/svm_gridsearch_time_iterations/'
subdir=datetime.strftime(datetime.now(), "%Y-%m-%d_%H-%M-%S")

label_names = ["No Fault", 
               "Bearing (1) Combination & Bearing (2) Inner", 
               "Bearing (1) Combination & Bearing (2) Ball", 
               "Bearing (1) Combination & Bearing (2) Outer", 
               "Bearing (1) Inner & Bearing (2) Combination", 
               "Bearing (1) Inner & Bearing (2) Ball", 
               "Bearing (1) Inner & Bearing (2) Outer", 
               "Bearing (1) Ball & Bearing (2) Combination", 
               "Bearing (1) Ball & Bearing (2) Inner", 
               "Bearing (1) Ball & Bearing (2) Outer", 
               "Bearing (1) Outer & Bearing (2) Combination", 
               "Bearing (1) Outer & Bearing (2) Inner", 
               "Bearing (1) Outer & Bearing (2) Ball", 
               "Bearing (1) Combination", 
               "Bearing (1) Inner", 
               "Bearing (1) Ball", 
               "Bearing (1) Outer", 
               "Bearing (2) Combination", 
               "Bearing (2) Inner", 
               "Bearing (2) Ball", 
               "Bearing (2) Outer"]

# Entradas de datos
data_train_x = pd.read_csv(f"{src_dir}/train/time/X_full.csv", header=None, dtype=np.float64).to_numpy()
data_train_y = pd.read_csv(f"{src_dir}/train/time/Y_full.csv", header=None, dtype=str).to_numpy()

data_test_x = pd.read_csv(f"{src_dir}/test/time/X_full.csv", header=None, dtype=np.float64).to_numpy()
data_test_y = pd.read_csv(f"{src_dir}/test/time/Y_full.csv", header=None, dtype=str).to_numpy()

# Preparacion de los datos
lb = LabelBinarizer()
y_train = lb.fit_transform(data_train_y)
y_test = lb.fit_transform(data_test_y)

y_train_label_values = y_train
y_test_label_values = y_test

X_train = data_train_x
X_test = data_test_x
y_train = y_train_label_values
y_test = y_test_label_values


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)


# Best parameters found
parameters = {'C':     [100],
              'kernel': ['rbf'],
              'gamma': [0.0001],
              'random_state': [41],
              'max_iter': [10000]
              }


score_values = {'accuracy': make_scorer(accuracy_score),
                'recall': make_scorer(recall_score, zero_division=0.0, average='macro'),
                'f1_macro': make_scorer(f1_score, average='macro', zero_division=0.0)}

clf_svm = svm.SVC(probability=True)
clf_gridsearchcv = GridSearchCV(clf_svm, param_grid=parameters, 
                                scoring=score_values,
                                refit='accuracy', verbose=3, cv=5,
                                error_score='raise')
clf_gridsearchcv.fit(X=X_train, y=np.argmax(y_train, axis=1))

clf_svm = clf_gridsearchcv.best_estimator_
y_pred_tr = clf_svm.predict(X_train).squeeze()
y_pred_te = clf_svm.predict(X_test).squeeze()


Path(f"{resultados_dir}{subdir}/").mkdir(parents=True, exist_ok=True)

# Guardamos el modelo entrenado
def save_model(trg_dir: str, filename: str, model):
    # save object to pickle file
    with open(f"{trg_dir}/{filename}.pickle", "wb") as fout:
        pickle.dump(model, fout)

save_model(model=clf_svm, trg_dir=f"{resultados_dir}{subdir}", filename="svm_classifier")
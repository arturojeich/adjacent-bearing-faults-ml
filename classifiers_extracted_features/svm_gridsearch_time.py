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

resultados_dir = './resultados/svm_gridsearch_time/'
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


#parameters = {'C':     [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10, 100],
#              'kernel': ['linear', 'rbf', 'sigmoid'],
#              'gamma': [0.00001, 0.0001, 0.001, 0.01, 0.1, 1.0, 10, 100, 'scale', 'auto'],
#              'random_state': [41],
#              'max_iter': [10000]
#              }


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

clf_svm = svm.SVC()
clf_gridsearchcv = GridSearchCV(clf_svm, param_grid=parameters, 
                                scoring=score_values,
                                refit='accuracy', verbose=3, cv=5,
                                error_score='raise')
clf_gridsearchcv.fit(X=X_train, y=np.argmax(y_train, axis=1))

clf_svm = clf_gridsearchcv.best_estimator_
y_pred_tr = clf_svm.predict(X_train).squeeze()
y_pred_te = clf_svm.predict(X_test).squeeze()


Path(f"{resultados_dir}{subdir}/").mkdir(parents=True, exist_ok=True)
def guardar_metricas(filepr, label, precision, recall, f1_score, support):
    filepr.write('{:-^132}\n'.format(""))
    filepr.write('|{:^50}|{:^15}|{:^15}|{:^15}|{:^15}|\n'.format("Label", "Precision", "TPR (Recall)", "FPR", "F1-score", "Support"))
    filepr.write('{:-^132}\n'.format(""))
    for class_id in range(len(label)):
        class_of_interest = label_names[class_id]
        filepr.write('|{:^50}|{:^15.3f}|{:^15.3f}|{:^15.3f}|{:^15.3f}|\n'.format(label[class_id], 
                                                                                  precision[class_id], 
                                                                                  recall[class_id], 
                                                                                  f1_score[class_id],
                                                                                  support[class_id]))
        filepr.write('{:-^132}\n'.format(""))


def plot_confusion_matrix(cm, classes, filepath, title='Confusion matrix', cmap=plt.cm.Blues, normalize=False):
    plt.imshow(cm , cmap=cmap)
    plt.title(title)
    plt.colorbar()
    tick_mark = np.arange(len(classes))
    plt.xticks(tick_mark, classes, rotation=40)
    plt.yticks(tick_mark, classes)
    if normalize:
        cm = cm.astype('float')/cm.sum(axis=1)[:,np.newaxis]
        cm = '%.2f'%cm
    thresh = cm.max()/2.0
    for i,j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        plt.text(j,i,cm[i,j], horizontalalignment='center',color='black')
    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predict label')
    plt.savefig(filepath, dpi=300, bbox_inches="tight")


# Salida de datos y visualizaciones
# Matriz de confusion
conf_matrix1 = confusion_matrix(y_true=np.argmax(y_train, axis=1), y_pred=y_pred_tr, labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
conf_matrix2 = confusion_matrix(y_true=np.argmax(y_test, axis=1), y_pred=y_pred_te, labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

# Matriz de confusion de datos de entrenamiento
plt.figure(figsize=(12,9))
plot_confusion_matrix(filepath=f"{resultados_dir}{subdir}/output_train.png", cm=conf_matrix1, classes=range(21), title="Confusion Matrix Train Set")


# Matriz de confusion de datos de prueba
plt.figure(figsize=(12,9))
plot_confusion_matrix(filepath=f"{resultados_dir}{subdir}/output_test.png", cm=conf_matrix2, classes=range(21), title="Confusion Matrix Test Set")

# Para calcular el fpr
def calc_fpr(conf_matrix):
    FP = conf_matrix.sum(axis=0) - np.diag(conf_matrix)  
    FN = conf_matrix.sum(axis=1) - np.diag(conf_matrix)
    TP = np.diag(conf_matrix)
    TN = conf_matrix.sum() - (FP + FN + TP)

    FP = FP.astype(float)
    FN = FN.astype(float)
    TP = TP.astype(float)
    TN = TN.astype(float)
    return FP/(FP + TN)

def guardar_metricas(filepr, label, precision, recall, fpr, f1_score, support):
    filepr.write('{:-^132}\n'.format(""))
    filepr.write('|{:^50}|{:^15}|{:^15}|{:^15}|{:^15}|{:^15}|\n'.format("Label", "Precision", "TPR (Recall)", "FPR", "F1-score", "Support"))
    filepr.write('{:-^132}\n'.format(""))
    for class_id in range(len(label)):
        class_of_interest = label_names[class_id]
        filepr.write('|{:^50}|{:^15.3f}|{:^15.3f}|{:^15.3f}|{:^15.3f}|{:^15.3f}|\n'.format(label[class_id], 
                                                                                  precision[class_id], 
                                                                                  recall[class_id], 
                                                                                  fpr[class_id], 
                                                                                  f1_score[class_id],
                                                                                  support[class_id]))
        filepr.write('{:-^132}\n'.format(""))

def guardar_prauc(filepr, filepath, label, y_predictions, y_true_values):
    pr_auc = []
    for class_id in range(len(label)):
        class_of_interest = label[class_id]

        calc_precision, calc_recall, calc_thresholds = precision_recall_curve(y_true_values[:, class_id], 
                                                                              y_predictions[:, class_id])

        pr_auc.append(auc(calc_recall, calc_precision))
        filepr.write(f"\n{class_of_interest} Precision/Recall AUC: {auc(calc_recall, calc_precision)}", )

    filepr.write('\n\n{:-^132}'.format(""))
    filepr.write(f"\nMacro Average Precision/Recall AUC: {np.mean(np.array(pr_auc))}", )

def guardar_precision(filepr, y_predictions, y_true_values):
    filepr.write('\n\n{:-^132}'.format(""))
    filepr.write(f"\nPrecision Macro: {precision_score(y_true_values, y_predictions, average='macro')}")
    filepr.write(f"\nPrecision Micro: {precision_score(y_true_values, y_predictions, average='micro')}")

def guardar_macro(filepr, precision_macro, recall_macro, fscore_macro, support_macro):
    filepr.write('\n\n{:-^132}'.format(""))
    filepr.write(f"\nPrecision Macro: {precision_macro}")
    filepr.write(f"\nRecall Macro: {recall_macro}")
    filepr.write(f"\nF1 Score Macro: {fscore_macro}")
    filepr.write(f"\nSupport Macro: {support_macro}")

#label_te_pre = y_pred_te
#label_te_true = y_test

#label_tr_pre = y_pred_tr
#label_tr_true = y_train

# La tabla debe tener 0 para los registros No Fault y 1 para los registros Fault.
label_te_pre = label_binarize(y_pred_te, classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
label_te_true = label_binarize(y_test, classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

label_tr_pre = label_binarize(y_pred_tr, classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
label_tr_true = label_binarize(y_train, classes=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])


precision, recall, fscore, support = metric_scores(y_true=label_tr_true, 
                                                   y_pred=label_tr_pre, 
                                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                   zero_division=0.0)
precision_macro_tr, recall_macro_tr, fscore_macro_tr, support_macro_tr = metric_scores(y_true=label_tr_true, 
                                                                            y_pred=label_tr_pre, 
                                                                            labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                                            average='macro',
                                                                            zero_division=0.0)

Path(f"{resultados_dir}{subdir}/train/").mkdir(parents=True, exist_ok=True)
with open(f"{resultados_dir}{subdir}/train/metricas.txt", 'w') as f:
    guardar_metricas(filepr=f, label=label_names, precision=precision, recall=recall, fpr=calc_fpr(conf_matrix1), f1_score=fscore, support=support)
    guardar_prauc(filepr=f, filepath=f"{resultados_dir}{subdir}/train/", 
                   label=label_names, y_predictions=label_tr_pre, 
                   y_true_values=label_tr_true)
    guardar_macro(filepr=f, precision_macro=precision_macro_tr, 
                  recall_macro=recall_macro_tr, fscore_macro=fscore_macro_tr, 
                  support_macro=support_macro_tr)
    
precision, recall, fscore, support = metric_scores(y_true=label_te_true, 
                                                   y_pred=label_te_pre, 
                                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                   zero_division=0.0)
precision_macro_te, recall_macro_te, fscore_macro_te, support_macro_te = metric_scores(y_true=label_te_true, 
                                                                            y_pred=label_te_pre, 
                                                                            labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                                            average='macro',
                                                                            zero_division=0.0)

Path(f"{resultados_dir}{subdir}/test/").mkdir(parents=True, exist_ok=True)
with open(f"{resultados_dir}{subdir}/test/metricas.txt", 'w') as f:
    guardar_metricas(filepr=f, label=label_names, precision=precision, recall=recall, fpr=calc_fpr(conf_matrix2), f1_score=fscore, support=support)
    guardar_prauc(filepr=f, filepath=f"{resultados_dir}{subdir}/test/", 
                   label=label_names, y_predictions=label_te_pre, 
                   y_true_values=label_te_true)
    guardar_macro(filepr=f, precision_macro=precision_macro_te, 
                  recall_macro=recall_macro_te, fscore_macro=fscore_macro_te, 
                  support_macro=support_macro_te)


end_time = time.time()
full_time = end_time - start_time

# Guardamos el diccionario de datos usado como parametros del gridsearchcv
with open(f"{resultados_dir}{subdir}/info.txt", "w") as f:
    f.write('\n\n{:-^132}'.format(""))
    f.write(f"\nExecution time: {time.strftime('%H h: %M m : %S s', time.gmtime(full_time))}")
    f.write(f"\nDiccionario de datos utilizado de entrada: \n{parameters}")
    f.write('\n\n{:-^132}'.format(""))
    f.write(f"\nResultados: \n{pd.DataFrame(clf_gridsearchcv.cv_results_).sort_values(by='rank_test_accuracy').to_string(index=False)}")
    f.write('\n\n{:-^132}'.format(""))
    f.write(f"\nMejor resultado: \n{clf_gridsearchcv.best_estimator_}")

# Guardamos el modelo entrenado
def save_model(trg_dir: str, filename: str, model):
    # save object to pickle file
    with open(f"{trg_dir}/{filename}.pickle", "wb") as fout:
        pickle.dump(model, fout)

save_model(model=clf_svm, trg_dir=f"{resultados_dir}{subdir}", filename="svm_classifier")
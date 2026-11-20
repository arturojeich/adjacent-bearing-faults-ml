
# Librerias y dependencias
import numpy as np
import pandas as pd
from keras.models import Sequential,Model,load_model
from keras.optimizers import Adam 
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from keras.layers import *
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt2
from sklearn.model_selection import train_test_split
import itertools
from keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import precision_recall_fscore_support as metric_scores
from keras import backend as K
from keras import backend as backend
from scikeras.wrappers import KerasClassifier
from sklearn.model_selection import GridSearchCV


from sklearn.metrics import confusion_matrix
from datetime import datetime
from pathlib import Path
from sklearn.metrics import precision_score
import tensorflow as tf
from sklearn.metrics import precision_recall_fscore_support as metric_scores
from sklearn.metrics import precision_recall_curve, auc
from datetime import datetime
from pathlib import Path
from sklearn.metrics import make_scorer, accuracy_score, roc_auc_score, f1_score, recall_score
import time


start_time = time.time()

# Variables globales
src_dir = './data_lstm/train_test_data'
resultados_dir = './resultados/lstm_gridsearch_time/'
subdir=datetime.strftime(datetime.now(), "%Y-%m-%d_%H-%M-%S")
N_seq = 20
number_features = 246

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


# Entrada de datos
data_train_x = np.load(f"{src_dir}/train/time/X_full.npy")
data_train_y = pd.read_csv(f"{src_dir}/train/time/Y_full.csv", header=None, dtype=str).to_numpy()

data_test_x = np.load(f"{src_dir}/test/time/X_full.npy")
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

# Funciones a utilizar    
def build(**kwargs) -> Model:
    backend.clear_session()
    if K.backend() == 'tensorflow':
        K.clear_session() 

    input_seq = Input(shape=(N_seq,number_features)) # MODIFICADO! Original: Input(shape=(number_features,N_seq))

    dc_layer1 = LSTM(kwargs['lstm_1'], return_sequences=True)(input_seq)
    dc_layer2 = LSTM(kwargs['lstm_2'])(dc_layer1)
    dc_layer3 = Dropout(kwargs['dropout'])(dc_layer2)

    dc_layer4 = Dense(21, activation=kwargs['activation'])(dc_layer3)
    
    model = Model(input_seq, dc_layer4)

    model.compile(optimizer=Adam(learning_rate=kwargs['learning_rate']),
                    loss=kwargs['loss'],
                    metrics=kwargs['metrics'])
    # Adding new attribute due to differences between KerasWrapper y Keras.Model
    #(KerasWrapper requires '.compiled' to recompile in case receives an uncompiled
    # model, and then continue. But we already compiled the model!
    model.compiled = True
    return model


# Recibimos cada item matriz de datos X y aplicamos la transformacion de Standard
# Scaler
def std_scale(X):
  scaler = StandardScaler()
  new_X = []
  for item in X:
    new_X.append(scaler.fit_transform(item.transpose())) # MODIFICADO!! Original: new_X.append(scaler.fit_transform(item))
    
  return np.array(new_X, dtype=np.float64)


X_train = std_scale(X_train)
X_test = std_scale(X_test)

# Parametros a utilizar
#parameters = dict(
#        model__lstm_1 = [30, 40, 50, 60, 70],
#        model__lstm_2 = [10, 20, 30, 40, 50],
#        model__dropout = [0.5],
#        model__activation = ['softmax'],
#        model__learning_rate=[0.1, 0.01, 0.001, 0.0001, 0.00001, 0.000001, 0.0000001],
#        model__loss = ['mean_squared_error'],
#        model__metrics = ['metrics']
#)

#parameters = dict(
#        model__lstm_1 = [100],
#        model__lstm_2 = [100],
#        model__dropout = [0.5],
#        model__activation = ['softmax'],
#        model__learning_rate=[0.001],
#        model__loss = ['mean_squared_error'],
#        model__metrics = [['accuracy']]
#)
#421
#parameters = dict(
#        model__lstm_1 = [80],
#        model__lstm_2 = [110],
#        model__dropout = [0.5],
#        model__activation = ['softmax'],
#        model__learning_rate=[0.0001],
#        model__loss = ['mean_squared_error'],
#        model__metrics = [['accuracy']]
#)
# 422
#parameters = dict(
#        model__lstm_1 = [80],
#        model__lstm_2 = [110],
#        model__dropout = [0.5],
#        model__activation = ['softmax'],
#        model__learning_rate=[0.00001],
#        model__loss = ['mean_squared_error'],
#        model__metrics = [['accuracy']]
#)
#423
#parameters = dict(
#        model__lstm_1 = [80],
#        model__lstm_2 = [110],
#        model__dropout = [0.5],
#        model__activation = ['softmax'],
#        model__learning_rate=[0.0001],
#        model__loss = ['mean_squared_error'],
#        model__metrics = [['accuracy']]
#)

parameters = dict(
        model__lstm_1 = [80],
        model__lstm_2 = [110],
        model__dropout = [0.5],
        model__activation = ['softmax'],
        model__learning_rate=[0.01],
        model__loss = ['mean_squared_error'],
        model__metrics = [['accuracy']]
)


score_values = {'accuracy': make_scorer(accuracy_score),
                'recall': make_scorer(recall_score, zero_division=0.0, average='macro'),
                'f1_macro': make_scorer(f1_score, average='macro', zero_division=0.0)}


# Ejecutamos la busqueda
#kc_classifier
#lstm_epochs = 100
#422
#lstm_epochs = 150
#423
#lstm_epochs = 200
#424
#lstm_epochs = 200
#425
lstm_epochs = 100
lstm_batch_size = 16
gridsearch_verbose = 2
gridsearch_cv = 2
gridsearch_n_jobs = 1

clf_lstm = KerasClassifier(model=build, epochs=lstm_epochs, 
                           batch_size=lstm_batch_size, 
                           verbose=gridsearch_verbose)

# Ejecucion del programa
clf_gridsearchcv = GridSearchCV(estimator=clf_lstm, cv=gridsearch_cv, 
                                n_jobs=1, param_grid=parameters, 
                                error_score=np.nan, refit='accuracy',
                                scoring=score_values,
                                verbose=3)

clf_gridsearchcv_results = clf_gridsearchcv.fit(X_train, y_train, 
                                                validation_data = (X_test, y_test))

Path(f"{resultados_dir}{subdir}/").mkdir(parents=True, exist_ok=True)

clf_lstm = clf_gridsearchcv.best_estimator_.model_

y_pred_tr = clf_lstm.predict(X_train, verbose=0).squeeze()
y_pred_te = clf_lstm.predict(X_test, verbose=0).squeeze()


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


# Matriz de confusion
conf_matrix1 = confusion_matrix(y_true=np.argmax(y_train, axis=1), y_pred=np.argmax(y_pred_tr, axis=1), labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])
conf_matrix2 = confusion_matrix(y_true=np.argmax(y_test, axis=1), y_pred=np.argmax(y_pred_te, axis=1), labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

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


label_te_pre = y_pred_te
label_te_true = y_test

label_tr_pre = y_pred_tr
label_tr_true = y_train


precision, recall, fscore, support = metric_scores(y_true=np.argmax(label_tr_true, axis=1), 
                                                   y_pred=np.argmax(label_tr_pre, axis=1), 
                                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                   zero_division=0.0)
precision_macro_tr, recall_macro_tr, fscore_macro_tr, support_macro_tr = metric_scores(y_true=np.argmax(label_tr_true, axis=1), 
                                                                            y_pred=np.argmax(label_tr_pre, axis=1), 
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
    
precision, recall, fscore, support = metric_scores(y_true=np.argmax(label_te_true, axis=1), 
                                                   y_pred=np.argmax(label_te_pre, axis=1), 
                                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                   zero_division=0.0)
precision_macro_te, recall_macro_te, fscore_macro_te, support_macro_te = metric_scores(y_true=np.argmax(label_te_true, axis=1), 
                                                                            y_pred=np.argmax(label_te_pre, axis=1), 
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
    model.save(f"{trg_dir}/{filename}.keras")

save_model(model=clf_lstm, trg_dir=f"{resultados_dir}{subdir}", filename="lstm_classifier")



# Validacion
val_dir = './data_lstm/validation_data/time'
X_val = np.load(f"{val_dir}/X_full.npy")
data_val_y = pd.read_csv(f"{val_dir}/Y_full.csv", header=None, dtype=str).to_numpy()

lb = LabelBinarizer()
label_val_true = lb.fit_transform(data_val_y)
X_val = std_scale(X_val)
label_val_pre = clf_lstm.predict(X_val, verbose=0).squeeze()
conf_matrix_val = confusion_matrix(y_true=np.argmax(label_val_true, axis=1), y_pred=np.argmax(label_val_pre, axis=1), 
                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20])

# Matriz de confusion de datos de prueba
plt.figure(figsize=(12,9))
plot_confusion_matrix(filepath=f"{resultados_dir}{subdir}/output_val.png", cm=conf_matrix_val, 
                      classes=range(21), title="Confusion Matrix Validation Set")



precision_val, recall_val, fscore_val, support_val = metric_scores(y_true=np.argmax(label_val_true, axis=1), 
                                                   y_pred=np.argmax(label_val_pre, axis=1), 
                                                   labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                   zero_division=0.0)
precision_macro_val, recall_macro_val, fscore_macro_val, support_macro_val = metric_scores(y_true=np.argmax(label_val_true, axis=1), 
                                                                            y_pred=np.argmax(label_val_pre, axis=1), 
                                                                            labels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
                                                                            average='macro',
                                                                            zero_division=0.0)

Path(f"{resultados_dir}{subdir}/val/").mkdir(parents=True, exist_ok=True)
with open(f"{resultados_dir}{subdir}/val/metricas.txt", 'w') as f:
    guardar_metricas(filepr=f, label=label_names, 
                     precision=precision_val, 
                     recall=recall_val, 
                     fpr=calc_fpr(conf_matrix_val), 
                     f1_score=fscore_val, 
                     support=support_val)
    guardar_prauc(filepr=f, filepath=f"{resultados_dir}{subdir}/val/", 
                   label=label_names, y_predictions=label_val_pre, 
                   y_true_values=label_val_true)
    guardar_macro(filepr=f, precision_macro=precision_macro_val, 
                  recall_macro=recall_macro_val, fscore_macro=fscore_macro_val, 
                  support_macro=support_macro_val)


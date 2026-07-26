#=================flask code starts here
from flask import Flask, render_template, request, redirect, url_for, session,send_from_directory
import pandas as pd #pandas to read and explore dataset
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from keras import layers
from keras.utils import to_categorical
from keras.models import Sequential, load_model, Model
import pickle
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from keras.callbacks import ModelCheckpoint
from keras.layers import Bidirectional, GRU, RepeatVector
from keras.layers import ConvLSTM2D, Dense, ConvLSTM1D, InputLayer, BatchNormalization, MaxPooling2D, Dropout, UpSampling2D, GlobalAveragePooling2D, Conv1D, Flatten
import os


app = Flask(__name__)
app.secret_key = 'welcome'

dataset = pd.read_csv("Dataset/UNSW_NB15.csv")
labels = np.unique(dataset['attack_cat'])
label_encoder = []
columns = dataset.columns
types = dataset.dtypes.values
for j in range(len(types)):
    name = types[j]
    if name == 'object': #finding column with object type
        le = LabelEncoder()
        dataset[columns[j]] = pd.Series(le.fit_transform(dataset[columns[j]].astype(str)))#encode all str columns to numeric
        label_encoder.append([columns[j], le])
dataset.drop_duplicates(inplace = True)#remove duplicates noisy data        
dataset.fillna(dataset.mean(), inplace = True)#replace missing values with mean
Y = dataset['attack_cat'].ravel()
Y = Y.astype('int')
dataset.drop(['attack_cat', 'label'], axis = 1,inplace=True)
#extracting X & Y training features and then normalizing extracted features
X = dataset.values
scaler = StandardScaler()
X = scaler.fit_transform(X)#normalize features
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2)
f = open('model/data.pckl', 'rb')
data = pickle.load(f)
f.close()
X_train, X_test, y_train, y_test = data
X_trains = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1, 1))
X_tests = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1, 1))
y_trains = to_categorical(y_train)
y_tests = to_categorical(y_test)

def getModel():
    global X_trains, X_tests, y_trains, y_tests
    ext_model = Sequential()
    #adding convlstm1d layer
    ext_model.add(ConvLSTM1D(filters=32, kernel_size=1, activation='relu', input_shape=(X_trains.shape[1], X_trains.shape[2], X_trains.shape[3]), return_sequences=True))
    #adding max layer as seqtoseq
    ext_model.add(MaxPooling2D(pool_size=(1, 1)))
    #adding convlstm1d layer
    ext_model.add(ConvLSTM1D(filters=32, kernel_size=1, activation='relu', return_sequences=True))
    ext_model.add(MaxPooling2D(pool_size=(1, 1)))  
    ext_model.add(Flatten())
    ext_model.add(RepeatVector(3))
    ext_model.add(Bidirectional(GRU(units=32))) #adding Bidirectional + GRU layer
    ext_model.add(Dense(64))
    ext_model.add(Dense(units = y_trains.shape[1], activation = 'softmax'))
    #compile and train the model
    ext_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy'])
    ext_model.load_weights("model/ext_weights.keras")
    return ext_model

@app.route('/Predict', methods=['GET', 'POST'])
def predictView():
    return render_template('Predict.html', msg='')

@app.route('/index', methods=['GET', 'POST'])
def index():
    return render_template('index.html', msg='')

@app.route('/UserLogin', methods=['GET', 'POST'])
def UserLogin():
    return render_template('UserLogin.html', msg='')

@app.route('/UserLoginAction', methods=['GET', 'POST'])
def UserLoginAction():
    if request.method == 'POST' and 't1' in request.form and 't2' in request.form:
        user = request.form['t1']
        password = request.form['t2']
        if user == "admin" and password == "admin":
            return render_template('UserScreen.html', msg="<font size=3 color=blue>Welcome "+user+"</font>")
        else:
            return render_template('UserLogin.html', msg="<font size=3 color=red>Invalid login details</font>")

@app.route('/Logout')
def Logout():
    return render_template('index.html', msg='')

@app.route('/PredictAction', methods=['GET', 'POST'])
def PredictAction():
    if request.method == 'POST':
        global scaler, labels
        ext_model = getModel()
        unsw_dataset = pd.read_csv("Dataset/unsw_test.csv") #load Unsw dataset
        unsw_dataset.fillna(dataset.mean(), inplace = True)
        unsw_dataset = unsw_dataset.values
        testData = scaler.fit_transform(unsw_dataset)#normalize unsw test data features
        testData = np.reshape(testData, (testData.shape[0], testData.shape[1], 1, 1))
        predict = ext_model.predict(testData)#apply extension model to predict attack type
        predict = np.argmax(predict, axis=1)        
        output = '<table border=1 align=center width=100%><tr>'
        output += '<th><font size="3" color="black">Test Data</font></th>'
        output += '<th><font size="3" color="blue">Predicted Intrusion Type</font></th></tr>'
        for i in range(len(predict)):
            output += "<tr>"
            output += '<td><font size="3" color="black">'+str(testData[i])+'</font></td>'
            if labels[predict[i]] == 'Normal':
                output += '<td><font size="4" color="green">'+labels[predict[i]]+'</font></td>'
            else:
                output += '<td><font size="4" color="red">'+labels[predict[i]]+'</font></td>'    
        output += "</table><br/><br/><br/><br/>"             
        return render_template('UserScreen.html', msg=output)

if __name__ == '__main__':
    app.run()    

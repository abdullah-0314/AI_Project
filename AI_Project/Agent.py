import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

#Task1
#Defining the Dataset
df=pd.read_excel('DataSet.xlsx')

#Task2
#Performing Data Analysis
#Printing first 5 values
print("\n=========================First 5 rows of DataSet=========================")
print(df.head())

#Printing Data Shape (no.of rows & columns of the Data in (x,y) format)
print("\n=========================Shape of DataSet=========================")
print(df.shape)

#Printing the type of data in the Dataset
print("\n====Type of DataSet====")
print(df.dtypes)

#Performing Class Distribution
print("\n=========================Class Distribution=========================")
print(df['Action (label)'].value_counts())


#Performing Statistical Analysis
print("\n=========================Statistical Analysis=========================")
print(df.describe().round(3))


#Task3
#Label Encoding
print("\n====Encoding Labels====")
le=LabelEncoder()
df['Action (label)']=le.fit_transform(df['Action (label)'])
print(df.head(20))


#Splitting Data
X=df[['Front (cm)', 'Left (cm)', 'Right (cm)']]
y=df['Action (label)']
# print(X.head())

# #Showing Missing Values
print("\n=========================Missing Values=========================")
print(df.isnull().sum())


#Splitting Data into 80/20
X_train, X_test, y_train, y_test=train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#Feature Scaling
sc=StandardScaler()
sc.fit(X_train)
X_train=sc.transform(X_train)
X_test=sc.transform(X_test)
X_train=pd.DataFrame(X_train, columns=['Front (cm)', 'Left (cm)', 'Right (cm)'])
X_test=pd.DataFrame(X_test, columns=['Front (cm)', 'Left (cm)', 'Right (cm)'])



#Task4
#Model Training
#Model used-> Decision Tree Classifier
dtc=DecisionTreeClassifier(max_depth=4, random_state=42)
dtc.fit(X_train, y_train)

#Prediction
print()
print("=========================Performing Prediction=========================")
predict=dtc.predict(X_test)
print("ACTUAL VALUE: ", le.inverse_transform(y_test.values))
print("PREDICTED VALUE: ",le.inverse_transform(predict))



#Task5
#Showing Accuracy Score
print()
print("=========================Accuracy Score=========================")
accuracy=accuracy_score(y_test, predict)
print("Accuracy:", accuracy*100, "%")

#Showing Classification Report
print()
print("=========================Classification Report=========================")
cr=classification_report(y_test, predict, zero_division=0)
print("Classification Report")
print(cr)

#Displaying Confusion Matrix
print()
print("=========================Confusion Matrix=========================")
cm=confusion_matrix(y_test, predict)
print(cm)



#Task6
#Visualizing Trained Decision Tree Model
plt.figure(figsize=(12, 8))
plot_tree(
    dtc,
    feature_names=['Front', 'Left', 'Right'],
    class_names=le.classes_,
    filled=True,
    rounded=True,
    fontsize=13
)
plt.show()



#Task7
#Model Testing
print()
print("====================***Model Testing***====================")
df1=pd.read_excel('DataSet1.xlsx')
df1_Scaled=sc.transform(df1)
df1_Scaled = pd.DataFrame(
    df1_Scaled,
    columns=['Front (cm)', 'Left (cm)', 'Right (cm)']
)
prediction=dtc.predict(df1_Scaled)
InverseTransform=le.inverse_transform(prediction)
for i, action in enumerate(InverseTransform, start=1):
    print(f"Sensor Reading{i}: {action}")



#Task8
"""
This model is not safe to deploy on a real robot because it is trained on a very small dataset. 
Real-world environments contain noise, moving objects, and many situations that are not present in the training data. 
As a result, the model may make incorrect decisions. 
To improve its reliability, more training data and further testing are required.
"""
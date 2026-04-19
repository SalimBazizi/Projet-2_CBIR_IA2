import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

if os.path.exists('modeles')==False:
    os.mkdir('modeles')

if os.path.exists('resultats')==False:
    os.mkdir('resultats')

list_descripteurs=[]
list_descripteurs.append('glcm')
list_descripteurs.append('haralick')
list_descripteurs.append('bit')
list_descripteurs.append('concat')

list_resultats=[]
meilleur_global_accuracy=0
meilleur_global_descripteur=''
meilleur_global_modele=''

for descripteur in list_descripteurs:
    signatures=np.load('resultats/Signatures_'+descripteur+'_RGB.npy')

    x=signatures[:,:-1].astype(float)
    y=signatures[:,-1].astype(int)

    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42,stratify=y)

    dt=DecisionTreeClassifier(random_state=42)
    rf=RandomForestClassifier(n_estimators=500,criterion='entropy',random_state=42,class_weight='balanced')
    svm=SVC(C=10,kernel='rbf',gamma='scale',class_weight='balanced',random_state=42)

    list_modeles=[]
    list_modeles.append(('DecisionTree',dt))
    list_modeles.append(('RandomForest',rf))
    list_modeles.append(('SVM',svm))

    meilleur_accuracy=0
    meilleur_modele=None
    meilleur_nom=''

    for nom_modele,modele in list_modeles:
        modele.fit(x_train,y_train)
        y_pred=modele.predict(x_test)

        accuracy=accuracy_score(y_test,y_pred)
        precision=precision_score(y_test,y_pred,average='weighted',zero_division=0)
        recall=recall_score(y_test,y_pred,average='weighted',zero_division=0)
        f1=f1_score(y_test,y_pred,average='weighted',zero_division=0)
        matrice=confusion_matrix(y_test,y_pred)

        ligne=[]
        ligne.append(descripteur)
        ligne.append(nom_modele)
        ligne.append(round(accuracy,4))
        ligne.append(round(precision,4))
        ligne.append(round(recall,4))
        ligne.append(round(f1,4))
        list_resultats.append(ligne)

        disp=ConfusionMatrixDisplay(confusion_matrix=matrice)
        disp.plot(colorbar=False)
        plt.title(descripteur+' - '+nom_modele)
        plt.savefig('resultats/confusion_'+descripteur+'_'+nom_modele+'.png')
        plt.close()

        print(descripteur,'-',nom_modele)
        print('accuracy =',round(accuracy,4))
        print('precision =',round(precision,4))
        print('recall =',round(recall,4))
        print('f1-score =',round(f1,4))
        print()

        if accuracy>meilleur_accuracy:
            meilleur_accuracy=accuracy
            meilleur_modele=modele
            meilleur_nom=nom_modele

        if accuracy>meilleur_global_accuracy:
            meilleur_global_accuracy=accuracy
            meilleur_global_descripteur=descripteur
            meilleur_global_modele=nom_modele

    joblib.dump(meilleur_modele,'modeles/meilleur_modele_'+descripteur+'.pkl')
    print('Meilleur modele pour',descripteur,':',meilleur_nom)
    print()

colonnes=['Descripteur','Modele','Accuracy','Precision','Recall','F1-Score']
df=pd.DataFrame(list_resultats,columns=colonnes)
df.to_csv('resultats/resultats_comparaison.csv',index=False)

with open('resultats/meilleur_modele.txt','w',encoding='utf-8') as f:
    f.write('Meilleur descripteur : '+meilleur_global_descripteur+'\n')
    f.write('Meilleur modele : '+meilleur_global_modele+'\n')
    f.write('Accuracy : '+str(round(meilleur_global_accuracy,4)))

print(df)
print()
print('Meilleur descripteur :',meilleur_global_descripteur)
print('Meilleur modele :',meilleur_global_modele)
print('Accuracy :',round(meilleur_global_accuracy,4))

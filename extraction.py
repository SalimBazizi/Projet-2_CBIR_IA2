import os
import json
import numpy as np
import pandas as pd
from descripteurs import extraire_carac


chemin_dossier='dataset/'

if os.path.exists('resultats')==False:
    os.mkdir('resultats')


def construire_dict_class(chemin_dossier):
    list_class=[]
    for x in os.listdir(chemin_dossier):
        path=os.path.join(chemin_dossier,x)
        if os.path.isdir(path):
            list_class.append(x)
    list_class.sort()

    dict_class={}
    for i,x in enumerate(list_class):
        dict_class[x]=i
    return dict_class


def extraction(chemin_dossier,descripteur):
    dict_class=construire_dict_class(chemin_dossier)

    with open('resultats/classes.json','w',encoding='utf-8') as f:
        json.dump(dict_class,f,ensure_ascii=False,indent=4)

    list_carac=[]
    list_base=[]

    for root,_,files in os.walk(chemin_dossier):
        for file in files:
            if file.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp')):
                path=os.path.join(root,file)
                chemin_relatif=os.path.relpath(path,chemin_dossier)
                chemin_relatif=chemin_relatif.replace('\\','/')
                nom_classe=os.path.dirname(chemin_relatif).split(os.sep)[0]

                if nom_classe in dict_class:
                    carac=extraire_carac(path,descripteur)
                    ligne1=carac+[dict_class[nom_classe]]
                    ligne2=carac+[dict_class[nom_classe],chemin_relatif]
                    list_carac.append(ligne1)
                    list_base.append(ligne2)
                    print(descripteur,'->',chemin_relatif)

    signatures=np.array(list_carac)
    base=np.array(list_base,dtype=object)

    np.save('resultats/Signatures_'+descripteur+'_RGB.npy',signatures)
    np.save('resultats/Base_'+descripteur+'_RGB.npy',base)

    df=pd.DataFrame(signatures)
    df.to_csv('resultats/Signatures_'+descripteur+'_RGB.csv',index=False)

    print('Sauvegarde terminee pour',descripteur)


def extraction_tout(chemin_dossier):
    extraction(chemin_dossier,'glcm')
    extraction(chemin_dossier,'haralick')
    extraction(chemin_dossier,'bit')
    extraction(chemin_dossier,'concat')


if __name__=='__main__':
    extraction_tout(chemin_dossier)

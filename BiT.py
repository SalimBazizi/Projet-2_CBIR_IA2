import cv2
import numpy as np


def bio_taxo(image):
    if image is None:
        raise ValueError("Image introuvable")

    if len(image.shape)==3:
        image=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)

    image=cv2.resize(image,(64,64))
    _,img_bin=cv2.threshold(image,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)

    q1=img_bin[0:32,0:32]
    q2=img_bin[0:32,32:64]
    q3=img_bin[32:64,0:32]
    q4=img_bin[32:64,32:64]

    centre=img_bin[16:48,16:48]
    contour=np.concatenate([img_bin[0,:],img_bin[-1,:],img_bin[:,0],img_bin[:,-1]])

    lignes=np.sum(np.abs(np.diff(img_bin/255,axis=1)))
    colonnes=np.sum(np.abs(np.diff(img_bin/255,axis=0)))

    list_carac=[]
    list_carac.append(float(np.mean(img_bin)))
    list_carac.append(float(np.std(img_bin)))
    list_carac.append(float(np.mean(q1)))
    list_carac.append(float(np.mean(q2)))
    list_carac.append(float(np.mean(q3)))
    list_carac.append(float(np.mean(q4)))
    list_carac.append(float(np.mean(centre)))
    list_carac.append(float(np.mean(contour)))
    list_carac.append(float(np.sum(img_bin==255)/img_bin.size))
    list_carac.append(float(np.sum(img_bin==0)/img_bin.size))
    list_carac.append(float(lignes))
    list_carac.append(float(colonnes))
    return list_carac

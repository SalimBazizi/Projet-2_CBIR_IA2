import cv2
import numpy as np
from scipy.spatial import distance
from skimage.feature import graycomatrix,graycoprops
from mahotas.features import haralick
from BiT import bio_taxo


def glcm_RGB(chemin):
    image=cv2.imread(chemin)
    image=cv2.resize(image,(128,128))
    list_carac=[]

    for i in range(3):
        canal=image[:,:,i]
        co_matrice=graycomatrix(canal,[1],[np.pi/2],None,symmetric=False,normed=False)
        contrast=graycoprops(co_matrice,'contrast')[0,0]
        dissimilarity=graycoprops(co_matrice,'dissimilarity')[0,0]
        homogeneity=graycoprops(co_matrice,'homogeneity')[0,0]
        correlation=graycoprops(co_matrice,'correlation')[0,0]
        energy=graycoprops(co_matrice,'energy')[0,0]
        ASM=graycoprops(co_matrice,'ASM')[0,0]
        features=[contrast,dissimilarity,homogeneity,correlation,energy,ASM]
        features=[float(x) for x in features]
        list_carac.extend(features)

    return list_carac


def haralick_feat_RGB(chemin):
    image=cv2.imread(chemin)
    image=cv2.resize(image,(128,128))
    list_carac=[]

    for i in range(3):
        canal=image[:,:,i]
        features=haralick(canal).mean(0).tolist()
        features=[float(x) for x in features]
        list_carac.extend(features)

    return list_carac


def bit_feat_RGB(chemin):
    image=cv2.imread(chemin)
    image=cv2.resize(image,(128,128))
    list_carac=[]

    for i in range(3):
        canal=image[:,:,i]
        features=bio_taxo(canal)
        features=[float(x) for x in features]
        list_carac.extend(features)

    return list_carac


def concat_feat_RGB(chemin):
    glcm=glcm_RGB(chemin)
    haralick_feat=haralick_feat_RGB(chemin)
    bit=bit_feat_RGB(chemin)
    return glcm+haralick_feat+bit


def extraire_carac(chemin,descripteur):
    if descripteur=='glcm':
        return glcm_RGB(chemin)
    if descripteur=='haralick':
        return haralick_feat_RGB(chemin)
    if descripteur=='bit':
        return bit_feat_RGB(chemin)
    if descripteur=='concat':
        return concat_feat_RGB(chemin)


def euclidienne(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=np.sqrt(np.sum((v1-v2)**2))
    return dist


def canberra_dist(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=distance.canberra(v1,v2)
    return dist


def cosinus_dist(v1,v2):
    v1=np.array(v1).astype('float')
    v2=np.array(v2).astype('float')
    dist=distance.cosine(v1,v2)
    return dist


def RechercheImageSimilaire(signatures,requette,distance_name,K=5,label_pred=None):
    list_img=[]

    for sig in signatures:
        cara=sig[:-2]
        label=sig[-2]
        chemin=sig[-1]

        if label_pred is not None:
            if int(label)!=int(label_pred):
                continue

        if distance_name=='canberra':
            dist=canberra_dist(cara,requette)
        if distance_name=='euclidienne':
            dist=euclidienne(cara,requette)
        if distance_name=='cosinus':
            dist=cosinus_dist(cara,requette)

        list_img.append((dist,chemin,label))

    list_img.sort(key=lambda x:x[0])
    return list_img[:K]

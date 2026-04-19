import os
import json
import joblib
import numpy as np
from PIL import Image
import streamlit as st
from descripteurs import extraire_carac,RechercheImageSimilaire

st.set_page_config(page_title='CBIR',layout='wide')

dataset_path='dataset'
fichier_users='users.json'

if os.path.exists(fichier_users)==False:
    users={}
    users['admin']='1234'
    users['etudiant']='ia2'
    with open(fichier_users,'w',encoding='utf-8') as f:
        json.dump(users,f,ensure_ascii=False,indent=4)

with open(fichier_users,'r',encoding='utf-8') as f:
    users=json.load(f)

if 'login' not in st.session_state:
    st.session_state['login']=False

if 'user' not in st.session_state:
    st.session_state['user']=''

if st.session_state['login']==False:
    st.title('Authentification')
    choix=st.selectbox('Choisir',['Login','Sign up'])

    if choix=='Login':
        nom=st.text_input('Nom utilisateur')
        mot_passe=st.text_input('Mot de passe',type='password')

        if st.button('Connexion'):
            if nom in users and users[nom]==mot_passe:
                st.session_state['login']=True
                st.session_state['user']=nom
                st.success('Connexion reussie')
            else:
                st.error('Nom utilisateur ou mot de passe incorrect')

    if choix=='Sign up':
        new_nom=st.text_input('Nouveau nom utilisateur')
        new_mot_passe=st.text_input('Nouveau mot de passe',type='password')
        conf_mot_passe=st.text_input('Confirmer le mot de passe',type='password')

        if st.button('Creer le compte'):
            if new_nom=='':
                st.error('Entrer un nom utilisateur')
            elif new_mot_passe=='':
                st.error('Entrer un mot de passe')
            elif new_nom in users:
                st.error('Ce nom utilisateur existe deja')
            elif new_mot_passe!=conf_mot_passe:
                st.error('Les mots de passe ne sont pas identiques')
            else:
                users[new_nom]=new_mot_passe
                with open(fichier_users,'w',encoding='utf-8') as f:
                    json.dump(users,f,ensure_ascii=False,indent=4)
                st.success('Compte cree avec succes')

    st.stop()

col1,col2=st.columns([4,1])
with col1:
    st.title('Application Web CBIR')
    st.write('Recherche d image par le contenu avec prediction de classe')
    st.write('Utilisateur connecte :',st.session_state['user'])
with col2:
    st.write('')
    st.write('')
    if st.button('Deconnexion'):
        st.session_state['login']=False
        st.session_state['user']=''
        st.rerun()

with open('resultats/classes.json','r',encoding='utf-8') as f:
    dict_class=json.load(f)

inv_class={v:k for k,v in dict_class.items()}

descripteur=st.selectbox('Choisir le descripteur',['glcm','haralick','bit','concat'],index=3)
distance=st.selectbox('Choisir la distance',['euclidienne','canberra','cosinus'])
K=st.selectbox('Choisir le nombre d images',[1,2,3,4,5,6,7,8,9,10])
image_upload=st.file_uploader('Televerser une image',type=['jpg','jpeg','png','bmp','webp'])

if image_upload is not None:
    image=Image.open(image_upload)
    st.image(image,caption='Image requette',width=300)

    with open('resultats/image_requette.png','wb') as f:
        f.write(image_upload.getbuffer())

    if st.button('Rechercher les images similaires'):
        carac=extraire_carac('resultats/image_requette.png',descripteur)
        carac_array=np.array([carac])

        modele=joblib.load('modeles/meilleur_modele_'+descripteur+'.pkl')
        prediction=modele.predict(carac_array)[0]
        classe_predite=inv_class[int(prediction)]

        st.write('Classe predite :',classe_predite)

        signatures=np.load('resultats/Base_'+descripteur+'_RGB.npy',allow_pickle=True)
        resultats=RechercheImageSimilaire(signatures,carac,distance,K,prediction)

        st.subheader('Resultats')
        for i in range(len(resultats)):
            dist=resultats[i][0]
            chemin=resultats[i][1]
            label=resultats[i][2]
            path=os.path.normpath(os.path.join(dataset_path,str(chemin)))
            st.image(path,caption='Image '+str(i+1),width=250)
            st.write('Distance :',round(float(dist),4))
            st.write('Classe :',inv_class[int(label)])
            st.write('Chemin :',chemin)
            st.write('------------------------------')

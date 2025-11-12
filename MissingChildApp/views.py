from django.shortcuts import render
from django.template import RequestContext
import pymysql
from django.http import HttpResponse
from django.conf import settings
from django.core.files.storage import FileSystemStorage
import datetime
import os
import cv2
import numpy as np
from tensorflow.keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json
from django.shortcuts import render
import face_recognition
from PIL import Image

global index
index = 0
global missing_child_classifier
global cascPath
global faceCascade

def index(request):
    if request.method == 'GET':
       return render(request, 'index.html', {})

def Login(request):
    if request.method == 'GET':
       return render(request, 'Login.html', {})

def Upload(request):
    if request.method == 'GET':
       return render(request, 'Upload.html', {})

def OfficialLogin(request):
    if request.method == 'POST':
      username = request.POST.get('t1', False)
      password = request.POST.get('t2', False)
      if username == 'admin' and password == 'admin':
       context= {'data':'welcome '+username}
       return render(request, 'OfficialScreen.html', context)
      else:
       context= {'data':'login failed'}
       return render(request, 'Login.html', context)

def ViewUpload(request):
    if request.method == 'GET':
        try:
            strdata = '''
                <table border=1 align=center width=100%>
                    <tr>
                        <th>Upload Person Name</th>
                        <th>Child Name</th>
                        <th>Contact No</th>
                        <th>Found Location</th>
                        <th>Child Image</th>
                        <th>Uploaded Date</th>
                        <th>Match Status</th>
                        <th>Similarity Score</th>
                    </tr>
            '''
            con = pymysql.connect(host='127.0.0.1',port = 3306,
                                user = 'root', password = 'root', 
                                database = 'MissingChildDB',charset='utf8')
            with con:
                cur = con.cursor()
                cur.execute("SELECT * FROM missing ORDER BY upload_date DESC")
                rows = cur.fetchall()
                for row in rows:
                    status_color = 'red' if 'ALERT' in str(row[6]) else 'green'
                    strdata += f'''
                        <tr>
                            <td>{row[0]}</td>
                            <td>{str(row[1])}</td>
                            <td>{row[2]}</td>
                            <td>{row[3]}</td>
                            <td><img src="/media/{row[4]}" width="200" height="200" 
                                style="object-fit: cover; border-radius: 10px;"></td>
                            <td>{str(row[5])}</td>
                            <td style="color: {status_color};">{str(row[6])}</td>
                            <td>{str(row[7]) if len(row) > 7 else 'N/A'}</td>
                        </tr>
                    '''
            strdata += '</table>'
        except Exception as e:
            strdata = f'<p style="color: red;">Error loading data: {str(e)}</p>'
        
        context = {'data': strdata}
        return render(request, 'ViewUpload.html', context)

def UploadAction(request):
    if request.method == 'POST' and request.FILES['t5']:
        try:
            person_name = request.POST.get('t1', False)
            child_name = request.POST.get('t2', False)
            contact_no = request.POST.get('t3', False)
            location = request.POST.get('t4', False)
            myfile = request.FILES['t5']
            
            # Validate image file
            allowed_types = ['image/jpeg', 'image/png', 'image/jpg']
            if myfile.content_type not in allowed_types:
                return render(request, 'Upload.html', 
                            {'data': 'Please upload only JPEG or PNG images.'})
            
            if myfile.size > 5242880:  # 5MB limit
                return render(request, 'Upload.html', 
                            {'data': 'Image size should be less than 5MB.'})

            fs = FileSystemStorage()
            image_name = f'{child_name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            filename = fs.save(image_name, myfile)
            uploaded_image_path = os.path.join(settings.MEDIA_ROOT, filename)

            # Face detection and recognition
            current_image = face_recognition.load_image_file(uploaded_image_path)
            current_face_encodings = face_recognition.face_encodings(current_image)

            if len(current_face_encodings) == 0:
                fs.delete(filename)
                return render(request, 'Upload.html', 
                            {'data': 'No face detected in the uploaded image. Please upload a clear face photo.'})

            # Database operations
            con = pymysql.connect(host='127.0.0.1', port=3306, user='root',
                                password='root', database='MissingChildDB', charset='utf8')
            
            try:
                with con:
                    cur = con.cursor()
                    # First, check if similarity_score column exists
                    cur.execute("""
                        SELECT COUNT(*)
                        FROM information_schema.columns
                        WHERE table_name = 'missing'
                        AND column_name = 'similarity_score'
                    """)
                    if cur.fetchone()[0] == 0:
                        # Add similarity_score column if it doesn't exist
                        cur.execute("ALTER TABLE missing ADD COLUMN similarity_score FLOAT")
                        con.commit()

                    cur.execute("SELECT child_name, image FROM missing")
                    existing_records = cur.fetchall()
                    
                    best_match = None
                    highest_similarity = 0
                    
                    for record in existing_records:
                        db_child_name, db_image = record
                        db_image_path = os.path.join(settings.MEDIA_ROOT, db_image)
                        
                        if os.path.exists(db_image_path):
                            db_image = face_recognition.load_image_file(db_image_path)
                            db_face_encodings = face_recognition.face_encodings(db_image)
                            
                            if db_face_encodings:
                                # Calculate face similarity
                                face_distance = face_recognition.face_distance(
                                    [db_face_encodings[0]], 
                                    current_face_encodings[0]
                                )[0]
                                similarity_score = (1 - face_distance) * 100
                                
                                if similarity_score > highest_similarity:
                                    highest_similarity = similarity_score
                                    best_match = db_child_name

                    # Determine status based on similarity
                    if highest_similarity > 60:  # 60% threshold
                        status = f'ALERT: Possible match found with {best_match} (Similarity: {highest_similarity:.2f}%)'
                    else:
                        status = f'No significant matches found (Best match: {highest_similarity:.2f}%)'

                    # Save record
                    now = datetime.datetime.now()
                    current_time = now.strftime("%Y-%m-%d %H:%M:%S")
                    
                    # Modified INSERT query to handle optional similarity_score
                    query = """INSERT INTO missing 
                             (person_name, child_name, contact_no, location, image, 
                              upload_date, status, similarity_score) 
                             VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"""
                    cur.execute(query, (person_name, child_name, contact_no, location,
                                      filename, current_time, status, highest_similarity))
                    con.commit()

            except Exception as e:
                fs.delete(filename)
                raise Exception(f"Database error: {str(e)}")

            context = {'data': f'Upload successful. {status}'}
            return render(request, 'Upload.html', context)

        except Exception as e:
            return render(request, 'Upload.html', 
                        {'data': f'Error processing upload: {str(e)}'})

    return render(request, 'Upload.html', {'data': 'Please upload an image.'})

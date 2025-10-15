import cv2
import os
import sqlite3
import time
import json
import base64
import numpy as np
import requests
import shutil
from datetime import datetime
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, Response
from flask_socketio import SocketIO, emit
import threading
import io
from PIL import Image
import random


# --- Flask App Setup ---
app = Flask(__name__)
app.secret_key = 'gvpt_attendance_system_secret_key_2024'
socketio = SocketIO(app, cors_allowed_origins="*")

# --- Configuration ---
DB_FILE = "university_personnel.db"
DATASET_DIR = "face_dataset"
TRAINER_FILE = "face_trainer.yml"
HAAR_CASCADE_URL = "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/haarcascade_frontalface_default.xml"
HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"
ATTENDANCE_DURATION_SECONDS = 10800  # 3 hours attendance window (default)
ENROLL_FACE_SAMPLES = 10
CAMERA_TIMEOUT_SECONDS = 10  # Camera will turn off after 10 seconds

# --- Global Variables ---
camera = None
face_detector = None
recognizer = None
db_conn_lock = threading.Lock()
attended_ids_this_session = set()
otp_store = {}

# --- Database Functions ---
def get_db_connection():
    conn = sqlite3.connect(DB_FILE, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database with a new structure for students and lecturers."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")

    # Table 'persons': Common information for everyone (students and lecturers)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS persons (
        sno INTEGER PRIMARY KEY AUTOINCREMENT,
        unique_id TEXT UNIQUE NOT NULL,
        name TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('student', 'lecturer')),
        bus_stop TEXT NOT NULL,
        payment TEXT NOT NULL CHECK(payment IN ('yes', 'no')),
        phone TEXT,
        phone_verified INTEGER NOT NULL DEFAULT 0
        )
    ''')

    # Table 'student_details': Specific information for students
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS student_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sno INTEGER NOT NULL,
            branch TEXT NOT NULL,
            year INTEGER NOT NULL,
            course TEXT NOT NULL CHECK(course IN ('b.tech', 'bba', 'mba', 'm.tech', 'bca', 'mca')),
            FOREIGN KEY (sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
    ''')
    
    # Table 'lecturer_details': Specific information for lecturers
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS lecturer_details (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sno INTEGER NOT NULL,
            department TEXT NOT NULL,
            designation TEXT NOT NULL,
            teaching_grade TEXT NOT NULL,
            FOREIGN KEY (sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
    ''')

    # Table 'attendance': Links to the main 'persons' table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_sno INTEGER NOT NULL,
            timestamp TEXT NOT NULL,
            frame_number INTEGER NOT NULL,
            FOREIGN KEY (person_sno) REFERENCES persons (sno) ON DELETE CASCADE
        )
    ''')

    # Table 'routes': No changes needed here
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS routes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            details TEXT NOT NULL
        )
    ''')

    conn.commit()
    # Attempt schema upgrades for existing DBs
    try:
        cursor.execute("ALTER TABLE persons ADD COLUMN phone TEXT")
    except Exception:
        pass
    try:
        cursor.execute("ALTER TABLE persons ADD COLUMN phone_verified INTEGER NOT NULL DEFAULT 0")
    except Exception:
        pass
    conn.commit()
    conn.close()

def setup_dependencies():
    """Downloads the Haar Cascade XML file if it doesn't exist."""
    if not os.path.exists(HAAR_CASCADE_FILENAME):
        print(f"Downloading face detector model ({HAAR_CASCADE_FILENAME})...")
        try:
            r = requests.get(HAAR_CASCADE_URL, allow_redirects=True)
            with open(HAAR_CASCADE_FILENAME, 'wb') as f:
                f.write(r.content)
            print("Download complete.")
        except Exception as e:
            print(f"[ERROR] Could not download the model. Check internet. Error: {e}")
            return None
    return cv2.CascadeClassifier(HAAR_CASCADE_FILENAME)

def setup_directories():
    """Create necessary directories."""
    if not os.path.exists(DATASET_DIR):
        os.makedirs(DATASET_DIR)

def train_model():
    """Trains the LBPH recognizer on the entire face dataset."""
    print("\n--- Training Model ---")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    
    faces, ids = [], []
    if not os.path.exists(DATASET_DIR) or not os.listdir(DATASET_DIR):
        print("[INFO] Dataset is empty or does not exist. Skipping training.")
        if os.path.exists(TRAINER_FILE):
            os.remove(TRAINER_FILE)
        return False

    for sno_folder in os.listdir(DATASET_DIR):
        user_path = os.path.join(DATASET_DIR, sno_folder)
        if not os.path.isdir(user_path): continue
        
        user_sno = int(sno_folder)
        for image_name in os.listdir(user_path):
            image_path = os.path.join(user_path, image_name)
            face_img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if face_img is None: continue
            
            faces.append(face_img)
            ids.append(user_sno)

    if not faces or not ids:
        print("[INFO] No valid faces found in dataset. Skipping training.")
        if os.path.exists(TRAINER_FILE):
            os.remove(TRAINER_FILE)
        return False

    print("Training on faces... Please wait.")
    recognizer.train(faces, np.array(ids))
    recognizer.write(TRAINER_FILE)
    print(f"Model trained successfully on {len(np.unique(ids))} people and saved.")
    return True

def ensure_camera_open():
    """Ensure the global camera is opened and available."""
    global camera
    if camera is None or not getattr(camera, 'isOpened', lambda: False)():
        try:
            temp_cam = cv2.VideoCapture(0)
            if temp_cam.isOpened():
                camera = temp_cam
                return True
            return False
        except Exception:
            return False

def setup_models():
    """Initializes camera, face detector, and recognizer."""
    global camera, face_detector, recognizer
    
    face_detector = setup_dependencies()
    if face_detector is None:
        raise RuntimeError("Could not initialize face detector")
    
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        print("Warning: Could not start camera. Some features may not work.")
        camera = None
    
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    if os.path.exists(TRAINER_FILE):
        recognizer.read(TRAINER_FILE)
        print("Face recognizer model loaded.")
    else:
        print("Recognizer trainer file not found. Please enroll someone to create it.")

# --- Flask Routes ---
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/camera/check', methods=['GET'])
def camera_check():
    """Probe the camera and (re)open it if needed."""
    try:
        ok = ensure_camera_open()
        return jsonify({'success': ok})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/enroll', methods=['POST'])
def enroll_person():
    """API endpoint to enroll a new person"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'message': 'No data received'}), 400
        
        # Extract data
        name = data.get('name', '').strip()
        unique_id = data.get('unique_id', '').strip()
        role = data.get('role', 'student').strip().lower()
        bus_stop = data.get('bus_stop', '').strip()
        payment = data.get('payment', 'no').strip().lower()
        phone = data.get('phone', '').strip()
        phone_verified = int(data.get('phone_verified', 0))
        
        # Role-specific data
        if role == 'student':
            branch = data.get('branch', '').strip()
            year = data.get('year', 1)
            course = data.get('course', 'b.tech').strip().lower()
        else:  # lecturer
            department = data.get('department', '').strip()
            designation = data.get('designation', '').strip()
            teaching_grade = data.get('teaching_grade', '').strip()
        
        # Validate required fields
        if not all([name, unique_id, bus_stop, phone]):
            return jsonify({'success': False, 'message': 'Missing required fields'}), 400
        if phone_verified != 1:
            return jsonify({'success': False, 'message': 'Phone not verified'}), 400
        
        if role == 'student' and not all([branch, course]):
            return jsonify({'success': False, 'message': 'Missing student-specific fields'}), 400
        
        if role == 'lecturer' and not all([department, designation, teaching_grade]):
            return jsonify({'success': False, 'message': 'Missing lecturer-specific fields'}), 400
        
        # Check for duplicate ID
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT sno FROM persons WHERE unique_id = ?", (unique_id,))
            if cursor.fetchone():
                conn.close()
                return jsonify({'success': False, 'message': f'ID {unique_id} already exists'}), 409
            
            # Insert into database
            try:
                cursor.execute("INSERT INTO persons (unique_id, name, role, bus_stop, payment, phone, phone_verified) VALUES (?, ?, ?, ?, ?, ?, ?)",
                             (unique_id, name, role, bus_stop, payment, phone, phone_verified))
                person_sno = cursor.lastrowid
                
                if role == 'student':
                    cursor.execute("INSERT INTO student_details (sno, branch, year, course) VALUES (?, ?, ?, ?)",
                                 (person_sno, branch, year, course))
                else:
                    cursor.execute("INSERT INTO lecturer_details (sno, department, designation, teaching_grade) VALUES (?, ?, ?, ?)",
                                 (person_sno, department, designation, teaching_grade))
                
                conn.commit()
                conn.close()
                
                # broadcast real-time enrollment
                socketio.emit('person_enrolled', {
                    'sno': person_sno,
                    'unique_id': unique_id,
                    'name': name,
                    'role': role,
                    'bus_stop': bus_stop,
                    'phone': phone,
                    'phone_verified': bool(phone_verified)
                })

                return jsonify({
                    'success': True, 
                    'message': f'{role.title()} {name} enrolled successfully',
                    'person_sno': person_sno
                })
                
            except sqlite3.IntegrityError as e:
                conn.rollback()
                conn.close()
                return jsonify({'success': False, 'message': f'Database error: {str(e)}'}), 500
                
    except Exception as e:
        return jsonify({'success': False, 'message': f'Server error: {str(e)}'}), 500

@app.route('/api/attendance', methods=['GET'])
def get_attendance():
    """Get attendance records"""
    try:
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT p.unique_id, p.name, p.role, a.timestamp
                FROM attendance a 
                JOIN persons p ON a.person_sno = p.sno
                ORDER BY a.timestamp DESC
                LIMIT 50
            ''')
            records = cursor.fetchall()
            conn.close()
            
            attendance_list = []
            for record in records:
                attendance_list.append({
                    'unique_id': record['unique_id'],
                    'name': record['name'],
                    'role': record['role'],
                    'timestamp': record['timestamp']
                })
            
            return jsonify({'success': True, 'attendance': attendance_list})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error fetching attendance: {str(e)}'}), 500

@app.route('/api/personnel', methods=['GET'])
def get_personnel():
    """Get all enrolled personnel"""
    try:
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute('''
                SELECT p.sno, p.role, p.unique_id, p.name, p.bus_stop,
                       s.course, s.year, s.branch,
                       l.department, l.designation, l.teaching_grade
                FROM persons p
                LEFT JOIN student_details s ON p.sno = s.sno
                LEFT JOIN lecturer_details l ON p.sno = l.sno
                ORDER BY p.role, p.name ASC
            ''')
            personnel = cursor.fetchall()
            conn.close()
            
            personnel_list = []
            for p in personnel:
                person_data = {
                    'sno': p['sno'],
                    'role': p['role'],
                    'unique_id': p['unique_id'],
                    'name': p['name'],
                    'bus_stop': p['bus_stop'],
                    'phone': None,
                    'phone_verified': False
                }
                # fetch phone
                try:
                    person_data['phone'] = p['phone'] if 'phone' in p.keys() else None
                    person_data['phone_verified'] = bool(p['phone_verified']) if 'phone_verified' in p.keys() else False
                except Exception:
                    pass
                
                if p['role'] == 'student':
                    person_data.update({
                        'course': p['course'],
                        'year': p['year'],
                        'branch': p['branch']
                    })
                else:
                    person_data.update({
                        'department': p['department'],
                        'designation': p['designation'],
                        'teaching_grade': p['teaching_grade']
                    })
                
                personnel_list.append(person_data)
            
            return jsonify({'success': True, 'personnel': personnel_list})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error fetching personnel: {str(e)}'}), 500

@app.route('/api/theme', methods=['POST'])
def set_theme():
    """Set user theme preference"""
    try:
        data = request.get_json()
        theme = data.get('theme', 'light')
        
        if theme not in ['light', 'dark', 'system']:
            return jsonify({'success': False, 'message': 'Invalid theme'}), 400
        
        session['theme'] = theme
        return jsonify({'success': True, 'theme': theme})
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error setting theme: {str(e)}'}), 500

@app.route('/api/theme', methods=['GET'])
def get_theme():
    """Get user theme preference"""
    theme = session.get('theme', 'light')
    return jsonify({'success': True, 'theme': theme})

@app.route('/api/sql/tables', methods=['GET'])
def get_tables():
    """Get all database tables"""
    try:
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
            tables = cursor.fetchall()
            conn.close()
            
            table_list = [table['name'] for table in tables]
            return jsonify({'success': True, 'tables': table_list})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error fetching tables: {str(e)}'}), 500

@app.route('/api/sql/table/<table_name>', methods=['GET'])
def get_table_data(table_name):
    """Get data from a specific table"""
    try:
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            # Get table schema
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            
            # Get table data
            cursor.execute(f"SELECT * FROM {table_name} LIMIT 100")
            rows = cursor.fetchall()
            conn.close()
            
            # Convert to list of dictionaries
            column_names = [col['name'] for col in columns]
            data = []
            for row in rows:
                data.append(dict(zip(column_names, row)))
            
            return jsonify({
                'success': True, 
                'table_name': table_name,
                'columns': column_names,
                'data': data
            })
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error fetching table data: {str(e)}'}), 500

@app.route('/api/sql/execute', methods=['POST'])
def execute_sql():
    """Execute SQL command"""
    try:
        data = request.get_json()
        if not data or 'sql' not in data:
            return jsonify({'success': False, 'message': 'No SQL command provided'}), 400
        
        sql_command = data['sql'].strip()
        if not sql_command:
            return jsonify({'success': False, 'message': 'Empty SQL command'}), 400
        
        # Security check - only allow SELECT, INSERT, UPDATE, DELETE, CREATE, DROP, ALTER
        allowed_commands = ['SELECT', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER', 'PRAGMA']
        first_word = sql_command.split()[0].upper()
        
        if first_word not in allowed_commands:
            return jsonify({'success': False, 'message': f'Command "{first_word}" not allowed. Only {", ".join(allowed_commands)} commands are permitted.'}), 400
        
        with db_conn_lock:
            conn = get_db_connection()
            cursor = conn.cursor()
            
            try:
                cursor.execute(sql_command)
                
                if first_word == 'SELECT' or first_word == 'PRAGMA':
                    # For SELECT queries, return the results
                    rows = cursor.fetchall()
                    if rows:
                        # Convert to list of dictionaries
                        column_names = [description[0] for description in cursor.description]
                        data = [dict(zip(column_names, row)) for row in rows]
                        conn.close()
                        return jsonify({
                            'success': True, 
                            'message': f'Query executed successfully. {len(data)} rows returned.',
                            'data': data,
                            'columns': column_names
                        })
                    else:
                        conn.close()
                        return jsonify({
                            'success': True, 
                            'message': 'Query executed successfully. No rows returned.',
                            'data': [],
                            'columns': []
                        })
                else:
                    # For other commands, commit and return affected rows
                    conn.commit()
                    affected_rows = cursor.rowcount
                    conn.close()
                    return jsonify({
                        'success': True, 
                        'message': f'Command executed successfully. {affected_rows} rows affected.',
                        'affected_rows': affected_rows
                    })
                    
            except Exception as sql_error:
                conn.rollback()
                conn.close()
                return jsonify({'success': False, 'message': f'SQL Error: {str(sql_error)}'}), 400
                
    except Exception as e:
        return jsonify({'success': False, 'message': f'Server error: {str(e)}'}), 500

# --- Socket.IO Events ---
@socketio.on('start_enrollment')
def handle_enrollment(data):
    """Handle face enrollment process"""
    emit('enrollment_status', {'message': 'Starting enrollment process...', 'status': 'info'})
    
    # Run enrollment in background thread
    thread = threading.Thread(target=enrollment_process, args=(data,))
    thread.start()

def enrollment_process(data):
    """Background enrollment process"""
    global camera, face_detector
    
    try:
        # Get person_sno from the enrollment data
        person_sno = data.get('person_sno')
        if not person_sno:
            socketio.emit('enrollment_status', {
                'message': 'Error: Person not found in database', 
                'status': 'error'
            })
            return
        
        if not ensure_camera_open():
            socketio.emit('enrollment_status', {
                'message': 'Error: Camera not available', 
                'status': 'error'
            })
            return
        
        # Create user directory
        user_dir = os.path.join(DATASET_DIR, str(person_sno))
        os.makedirs(user_dir, exist_ok=True)
        
        count = 0
        start_time = time.time()
        
        socketio.emit('enrollment_status', {
            'message': f'Look at the camera. Capturing {ENROLL_FACE_SAMPLES} samples...', 
            'status': 'info'
        })
        
        while count < ENROLL_FACE_SAMPLES:
            if time.time() - start_time > 60:  # 60-second timeout
                raise Exception("Enrollment timed out")
            
            ret, frame = camera.read()
            if not ret:
                continue
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            
            if len(faces) > 0:
                (x, y, w, h) = faces[0]  # Use first detected face
                count += 1
                cv2.imwrite(os.path.join(user_dir, f"{count}.jpg"), gray[y:y+h, x:x+w])
                
                progress = (count / ENROLL_FACE_SAMPLES) * 100
                socketio.emit('enrollment_status', {
                    'message': f'Sample {count}/{ENROLL_FACE_SAMPLES} captured', 
                    'status': 'info',
                    'progress': progress
                })
                time.sleep(0.5)  # Give user time to move slightly
        
        socketio.emit('enrollment_status', {
            'message': 'Face capture complete. Training model...', 
            'status': 'info',
            'progress': 100
        })
        
        # Train the model
        if train_model():
            socketio.emit('enrollment_status', {
                'message': 'Enrollment completed successfully!', 
                'status': 'success'
            })
        else:
            socketio.emit('enrollment_status', {
                'message': 'Enrollment completed but model training failed', 
                'status': 'warning'
            })
        
        # Camera timeout - turn off camera after enrollment
        if camera and camera.isOpened():
            camera.release()
            print("Camera released after enrollment process")
            
    except Exception as e:
        socketio.emit('enrollment_status', {
            'message': f'Enrollment error: {str(e)}', 
            'status': 'error'
        })
        
        # Cleanup on error
        if 'user_dir' in locals() and os.path.exists(user_dir):
            shutil.rmtree(user_dir)

@socketio.on('start_attendance')
def handle_attendance(data=None):
    """Handle attendance session"""
    emit('attendance_status', {'message': 'Starting attendance session...', 'status': 'info'})
    
    # Run attendance in background thread
    thread = threading.Thread(target=attendance_process, args=(data or {},))
    thread.start()

def attendance_process(data):
    """Background attendance process"""
    global camera, face_detector, recognizer, attended_ids_this_session
    
    try:
        if not os.path.exists(TRAINER_FILE):
            socketio.emit('attendance_status', {
                'message': 'Error: Model not trained yet', 
                'status': 'error'
            })
            return
        
        if not ensure_camera_open():
            socketio.emit('attendance_status', {
                'message': 'Error: Camera not available', 
                'status': 'error'
            })
            return
        
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        recognizer.read(TRAINER_FILE)
        
        attended_ids_this_session.clear()
        frame_counter = 0
        start_time = time.time()
        duration = int(data.get('duration_seconds', ATTENDANCE_DURATION_SECONDS)) if isinstance(data, dict) else ATTENDANCE_DURATION_SECONDS
        
        socketio.emit('attendance_status', {
            'message': f'Attendance session active for {duration} seconds', 
            'status': 'info'
        })
        
        while time.time() - start_time < duration:
            ret, frame = camera.read() if camera is not None else (False, None)
            if not ret:
                # Try to recover camera
                if not ensure_camera_open():
                    time.sleep(0.2)
                    continue
                else:
                    ret, frame = camera.read()
                    if not ret:
                        time.sleep(0.2)
                        continue
            
            frame_counter += 1
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
            
            for (x, y, w, h) in faces:
                face_roi = gray[y:y+h, x:x+w]
                person_sno, confidence = recognizer.predict(face_roi)
                
                if confidence < 80:  # Lower confidence is better
                    with db_conn_lock:
                        conn = get_db_connection()
                        cursor = conn.cursor()
                        cursor.execute("SELECT name, unique_id FROM persons WHERE sno = ?", (person_sno,))
                        result = cursor.fetchone()
                        conn.close()
                    
                    if result:
                        name, unique_id = result['name'], result['unique_id']
                        
                        if unique_id not in attended_ids_this_session:
                            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                            
                            with db_conn_lock:
                                conn = get_db_connection()
                                cursor = conn.cursor()
                                cursor.execute("INSERT INTO attendance (person_sno, timestamp, frame_number) VALUES (?, ?, ?)",
                                             (person_sno, timestamp, frame_counter))
                                conn.commit()
                                conn.close()
                            
                            attended_ids_this_session.add(unique_id)
                            
                            # Send real-time update
                            socketio.emit('attendance_update', {
                                'name': name,
                                'unique_id': unique_id,
                                'timestamp': timestamp
                            })
            
            remaining_time = int(duration - (time.time() - start_time))
            socketio.emit('attendance_progress', {
                'remaining_time': remaining_time,
                'total_time': duration
            })
            
            time.sleep(0.1)  # Small delay to prevent overwhelming
        
        # Camera timeout - turn off camera after session
        if camera and camera.isOpened():
            camera.release()
            print("Camera released after attendance session")
        
        socketio.emit('attendance_status', {
            'message': 'Attendance session completed', 
            'status': 'success'
        })
        
    except Exception as e:
        socketio.emit('attendance_status', {
            'message': f'Attendance error: {str(e)}', 
            'status': 'error'
        })

# --- Initialize Application ---
def initialize_app():
    """Initialize the application"""
    print("Initializing GVPT Attendance System...")
    setup_directories()
    init_db()
    setup_models()
    print("Application initialized successfully!")

# --- Bus/Route Management ---

def ensure_bus_tables():
    with db_conn_lock:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS buses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                capacity INTEGER NOT NULL DEFAULT 40
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS bus_routes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bus_id INTEGER NOT NULL,
                route_json TEXT NOT NULL,
                FOREIGN KEY (bus_id) REFERENCES buses(id) ON DELETE CASCADE
            )
        ''')
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS bus_assignments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                bus_id INTEGER NOT NULL,
                person_sno INTEGER NOT NULL,
                seat_number INTEGER NOT NULL,
                UNIQUE(bus_id, seat_number),
                UNIQUE(bus_id, person_sno),
                FOREIGN KEY (bus_id) REFERENCES buses(id) ON DELETE CASCADE,
                FOREIGN KEY (person_sno) REFERENCES persons(sno) ON DELETE CASCADE
            )
        ''')
        # seed 6 buses if none
        cursor.execute('SELECT COUNT(1) FROM buses')
        count = cursor.fetchone()[0]
        if count == 0:
            for i in range(1, 7):
                cursor.execute('INSERT OR IGNORE INTO buses (name, capacity) VALUES (?, ?)', (f'Bus {i}', 40))
        # seed routes for first two buses (Gajuwaka <-> Rushikonda corridor)
        # One way
        cursor.execute('SELECT COUNT(1) FROM bus_routes')
        routes_count = cursor.fetchone()[0]
        if routes_count == 0:
            stops_oneway = [
                'Gajuwaka', 'NAD', 'Maddilapalem', 'Hanumanthavaka', 'Jodugullapalem', 'Rushikonda'
            ]
            stops_return = list(reversed(stops_oneway))
            # bus 1 one-way, bus 2 reverse
            cursor.execute('SELECT id FROM buses ORDER BY id LIMIT 2')
            ids = [row[0] for row in cursor.fetchall()]
            if len(ids) >= 1:
                cursor.execute('INSERT INTO bus_routes (bus_id, route_json) VALUES (?, ?)', (ids[0], json.dumps(stops_oneway)))
            if len(ids) >= 2:
                cursor.execute('INSERT INTO bus_routes (bus_id, route_json) VALUES (?, ?)', (ids[1], json.dumps(stops_return)))
        conn.commit()
        conn.close()

@app.route('/api/buses', methods=['GET'])
def api_get_buses():
    try:
        ensure_bus_tables()
        with db_conn_lock:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute('SELECT id, name, capacity FROM buses ORDER BY id')
            buses = [dict(id=r[0], name=r[1], capacity=r[2]) for r in cur.fetchall()]
            # routes
            cur.execute('SELECT bus_id, route_json FROM bus_routes')
            route_map = {}
            for r in cur.fetchall():
                route_map.setdefault(r[0], json.loads(r[1]))
            # assignments count
            cur.execute('SELECT bus_id, COUNT(1) FROM bus_assignments GROUP BY bus_id')
            counts = {row[0]: row[1] for row in cur.fetchall()}
            conn.close()
        for b in buses:
            b['route'] = route_map.get(b['id'], [])
            b['assigned'] = counts.get(b['id'], 0)
        return jsonify({'success': True, 'buses': buses})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/buses', methods=['POST'])
def api_update_buses():
    try:
        ensure_bus_tables()
        data = request.get_json() or {}
        buses = data.get('buses', [])
        with db_conn_lock:
            conn = get_db_connection()
            cur = conn.cursor()
            for b in buses:
                bus_id = b.get('id')
                name = b.get('name')
                capacity = int(b.get('capacity', 40))
                route = b.get('route', [])
                if bus_id:
                    cur.execute('UPDATE buses SET name = ?, capacity = ? WHERE id = ?', (name, capacity, bus_id))
                    cur.execute('DELETE FROM bus_routes WHERE bus_id = ?', (bus_id,))
                    cur.execute('INSERT INTO bus_routes (bus_id, route_json) VALUES (?, ?)', (bus_id, json.dumps(route)))
            conn.commit()
            conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/buses/assign', methods=['POST'])
def api_assign_bus_seats():
    try:
        ensure_bus_tables()
        # Assignment strategy: for each bus, assign persons whose bus_stop is on route, up to capacity
        with db_conn_lock:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute('SELECT id, name, capacity FROM buses ORDER BY id')
            buses = cur.fetchall()
            # Build route map
            cur.execute('SELECT bus_id, route_json FROM bus_routes')
            route_map = {row[0]: set(json.loads(row[1])) for row in cur.fetchall()}
            # Clear previous assignments
            cur.execute('DELETE FROM bus_assignments')
            # Get all persons
            cur.execute('SELECT sno, bus_stop FROM persons')
            people = cur.fetchall()
            # Assign
            for b in buses:
                bus_id, capacity = b[0], b[2]
                stops = route_map.get(bus_id, set())
                eligible = [p for p in people if p[1] in stops]
                # Fill seats in deterministic order by sno
                seat_no = 1
                for p in sorted(eligible, key=lambda x: x[0]):
                    if seat_no > capacity:
                        break
                    cur.execute('INSERT INTO bus_assignments (bus_id, person_sno, seat_number) VALUES (?, ?, ?)', (bus_id, p[0], seat_no))
                    seat_no += 1
            conn.commit()
            conn.close()
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/buses/roster', methods=['GET'])
def api_bus_roster():
    try:
        ensure_bus_tables()
        with db_conn_lock:
            conn = get_db_connection()
            cur = conn.cursor()
            cur.execute('''
                SELECT b.id as bus_id, b.name as bus_name, b.capacity, a.seat_number, p.unique_id, p.name, p.role, p.bus_stop, p.phone, p.phone_verified
                FROM buses b
                LEFT JOIN bus_assignments a ON a.bus_id = b.id
                LEFT JOIN persons p ON p.sno = a.person_sno
                ORDER BY b.id, a.seat_number
            ''')
            rows = cur.fetchall()
            conn.close()
        roster = {}
        for r in rows:
            bus_id = r[0]
            roster.setdefault(bus_id, {
                'bus_id': r[0],
                'bus_name': r[1],
                'capacity': r[2],
                'seats': []
            })
            roster[bus_id]['seats'].append({
                'seat_number': r[3],
                'unique_id': r[4],
                'name': r[5],
                'role': r[6],
                'bus_stop': r[7],
                'phone': r[8],
                'phone_verified': bool(r[9]) if r[9] is not None else False
            })
        return jsonify({'success': True, 'roster': list(roster.values())})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

# --- OTP Verification Endpoints ---

def generate_otp():
    return f"{random.randint(100000, 999999)}"

@app.route('/api/otp/send', methods=['POST'])
def api_otp_send():
    try:
        data = request.get_json() or {}
        phone = str(data.get('phone', '')).strip()
        if not phone:
            return jsonify({'success': False, 'message': 'Phone required'}), 400
        code = generate_otp()
        otp_store[phone] = {
            'code': code,
            'expires_at': time.time() + 300
        }
        # In real deployment, send via SMS. For local testing, return code in response.
        return jsonify({'success': True, 'message': 'OTP sent', 'dev_otp': code})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

@app.route('/api/otp/verify', methods=['POST'])
def api_otp_verify():
    try:
        data = request.get_json() or {}
        phone = str(data.get('phone', '')).strip()
        code = str(data.get('code', '')).strip()
        if not phone or not code:
            return jsonify({'success': False, 'message': 'Phone and code required'}), 400
        entry = otp_store.get(phone)
        if not entry:
            return jsonify({'success': False, 'message': 'OTP not requested'}), 400
        if time.time() > entry['expires_at']:
            otp_store.pop(phone, None)
            return jsonify({'success': False, 'message': 'OTP expired'}), 400
        if code != entry['code']:
            return jsonify({'success': False, 'message': 'Invalid code'}), 400
        # success
        otp_store.pop(phone, None)
        return jsonify({'success': True})
    except Exception as e:
        return jsonify({'success': False, 'message': str(e)}), 500

if __name__ == '__main__':
    initialize_app()
    print("Starting Flask server on http://127.0.0.1:5000")
    socketio.run(app, debug=True, host='127.0.0.1', port=5000)

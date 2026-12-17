import mysql.connector
from mysql.connector import Error
import pandas as pd

DB_CONFIG = {
    'host': 'localhost',
    'user': 'root',
    'password': '',
    'database': 'project_psd'
}

def get_connection():
    try:
        conn = mysql.connector.connect(
            host=DB_CONFIG['host'],
            user=DB_CONFIG['user'],
            password=DB_CONFIG['password']
        )
        if conn.is_connected():
            cursor = conn.cursor()
            cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
            cursor.execute(f"USE {DB_CONFIG['database']}")
            conn.database = DB_CONFIG['database']
            return conn
    except Error as e:
        print(f"Error connecting to MySQL: {e}")
        return None

def init_database():
    conn = get_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students_raw (
                id INT AUTO_INCREMENT PRIMARY KEY,
                school VARCHAR(10), sex VARCHAR(5), age INT,
                address VARCHAR(5), famsize VARCHAR(5),
                Pstatus VARCHAR(5), Medu INT, Fedu INT,
                Mjob VARCHAR(20), Fjob VARCHAR(20),
                reason VARCHAR(20), guardian VARCHAR(20),
                traveltime INT, studytime INT, failures INT,
                schoolsup VARCHAR(5), famsup VARCHAR(5),
                paid VARCHAR(5), activities VARCHAR(5),
                nursery VARCHAR(5), higher VARCHAR(5),
                internet VARCHAR(5), romantic VARCHAR(5),
                famrel INT, freetime INT, goout INT,
                Dalc INT, Walc INT, health INT, absences INT,
                G1 INT, G2 INT, G3 INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students_clean (
                id INT AUTO_INCREMENT PRIMARY KEY,
                age INT, studytime INT, failures INT,
                absences INT, famrel INT, freetime INT,
                goout INT, Dalc INT, Walc INT, health INT,
                Medu INT, Fedu INT, traveltime INT,
                G1 FLOAT, G2 FLOAT, G3 FLOAT,
                sex_M INT, address_U INT,
                internet_yes INT, higher_yes INT,
                passed INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                id INT AUTO_INCREMENT PRIMARY KEY,
                age INT, studytime INT, goout INT,
                sex VARCHAR(5), address VARCHAR(5),
                Medu INT, Fedu INT,
                G1 FLOAT, G2 FLOAT,
                internet VARCHAR(5), paid VARCHAR(5),
                prediction VARCHAR(20),
                probability FLOAT,
                model_used VARCHAR(50),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS clustering_results (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_index INT,
                cluster_id INT,
                cluster_label VARCHAR(50),
                G3 FLOAT,
                studytime INT,
                absences INT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.commit()
        return True
    except Error as e:
        print(f"Error initializing database: {e}")
        return False
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

def save_raw_data(df):
    conn = get_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE students_raw")
        cols = [c for c in df.columns if c in [
            'school','sex','age','address','famsize','Pstatus','Medu','Fedu',
            'Mjob','Fjob','reason','guardian','traveltime','studytime','failures',
            'schoolsup','famsup','paid','activities','nursery','higher','internet',
            'romantic','famrel','freetime','goout','Dalc','Walc','health','absences',
            'G1','G2','G3'
        ]]
        placeholders = ', '.join(['%s'] * len(cols))
        col_names = ', '.join(cols)
        query = f"INSERT INTO students_raw ({col_names}) VALUES ({placeholders})"
        for _, row in df[cols].iterrows():
            cursor.execute(query, tuple(row))
        conn.commit()
        return True
    except Error as e:
        print(f"Error saving raw data: {e}")
        return False
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

def save_clean_data(df):
    conn = get_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE students_clean")
        cols = [c for c in df.columns if c in [
            'age','studytime','failures','absences','famrel','freetime','goout',
            'Dalc','Walc','health','Medu','Fedu','traveltime','G1','G2','G3',
            'sex_M','address_U','internet_yes','higher_yes','passed'
        ]]
        placeholders = ', '.join(['%s'] * len(cols))
        col_names = ', '.join(cols)
        query = f"INSERT INTO students_clean ({col_names}) VALUES ({placeholders})"
        for _, row in df[cols].iterrows():
            cursor.execute(query, tuple(row))
        conn.commit()
        return True
    except Error as e:
        print(f"Error saving clean data: {e}")
        return False
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

def save_prediction(data: dict):
    conn = get_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        query = """
            INSERT INTO predictions
            (age, studytime, goout, sex, address, Medu, Fedu, G1, G2, internet, paid, prediction, probability, model_used)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        """
        cursor.execute(query, (
            data['age'], data['studytime'], data['goout'],
            data['sex'], data['address'], data['Medu'], data['Fedu'],
            data['G1'], data['G2'], data['internet'], data['paid'],
            data['prediction'], data['probability'], data['model_used']
        ))
        conn.commit()
        return True
    except Error as e:
        print(f"Error saving prediction: {e}")
        return False
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

def get_predictions():
    conn = get_connection()
    if conn is None:
        return pd.DataFrame()
    try:
        query = "SELECT * FROM predictions ORDER BY created_at DESC LIMIT 50"
        df = pd.read_sql(query, conn)
        return df
    except Error as e:
        print(f"Error fetching predictions: {e}")
        return pd.DataFrame()
    finally:
        if conn.is_connected():
            conn.close()

def save_clustering_results(df_result):
    conn = get_connection()
    if conn is None:
        return False
    try:
        cursor = conn.cursor()
        cursor.execute("TRUNCATE TABLE clustering_results")
        label_map = {0: "Siswa Berprestasi", 1: "Siswa Rata-rata", 2: "Siswa Perlu Perhatian"}
        for idx, row in df_result.iterrows():
            cluster = int(row['cluster'])
            cursor.execute("""
                INSERT INTO clustering_results (student_index, cluster_id, cluster_label, G3, studytime, absences)
                VALUES (%s,%s,%s,%s,%s,%s)
            """, (idx, cluster, label_map.get(cluster, f"Cluster {cluster}"),
                  float(row.get('G3', 0)), int(row.get('studytime', 0)), int(row.get('absences', 0))))
        conn.commit()
        return True
    except Error as e:
        print(f"Error saving clustering: {e}")
        return False
    finally:
        if conn.is_connected():
            cursor.close()
            conn.close()

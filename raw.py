from typing import Dict, Any, List, Tuple, Optional
from datetime import datetime, time as time_, timedelta
from dateutil.relativedelta import relativedelta
from zoneinfo import ZoneInfo
import pytz
import json
import pandas as pd
import time
import os
from pathlib import Path
from io import BytesIO
import io
import base64
from PIL import Image, ImageFile
from pillow_heif import register_heif_opener
import pyheif
import exifread
import exif
import cv2
import numpy as np
import boto3
import contextlib
from pyspark.sql.functions import udf, lit, col, concat, struct, regexp_replace, max as _max, min as _min, coalesce
from pyspark.sql.types import StringType
from pyspark.sql import DataFrame
from delta.tables import DeltaTable
from pathlib import Path

# Initialize PIL for HEIC support and truncated images
register_heif_opener()
ImageFile.LOAD_TRUNCATED_IMAGES = True
MAX_IMAGE_SIZE = 1024

# AWS S3 Configuration
AWS_DEFAULT_REGION = 'ap-southeast-1'
S3_BUCKET_NAME = 'roojai-file-storage'

# S3 Download Credentials
S3_DOWNLOAD_ACCESS_KEY = 'casca'
S3_DOWNLOAD_SECRET_KEY = 'cas'

# S3 Upload Credentials
S3_UPLOAD_ACCESS_KEY = 'Kcasc3'
S3_UPLOAD_SECRET_KEY = 'fafdsf'

# SageMaker Credentials
SAGEMAKER_ACCESS_KEY = 'fdfs'
SAGEMAKER_SECRET_KEY = 'fDAFds'
SAGEMAKER_ENDPOINT_NAME_DAMAGE_DETECTION = 'damagedetection-viewclassifier-endpoint'
SAGEMAKER_ENDPOINT_CONFIG_DAMAGE_DETECTION = 'photoInspection-damagedetection-viewclassifier-g5'

SAGEMAKER_ENDPOINT_NAME_OCR = 'carplate-odometer-endpoint'
SAGEMAKER_ENDPOINT_CONFIG_OCR = 'photoInspection-carplate-odometer-g4'


# Initialize Boto3 clients
s3_download_session = boto3.Session(
    aws_access_key_id=S3_DOWNLOAD_ACCESS_KEY,
    aws_secret_access_key=S3_DOWNLOAD_SECRET_KEY
)
s3_upload_client = boto3.client(
    's3',
    aws_access_key_id=S3_UPLOAD_ACCESS_KEY,
    aws_secret_access_key=S3_UPLOAD_SECRET_KEY
)
sagemaker_client = boto3.client(
    'sagemaker',
    region_name=AWS_DEFAULT_REGION,
    aws_access_key_id=SAGEMAKER_ACCESS_KEY,
    aws_secret_access_key=SAGEMAKER_SECRET_KEY
)
sagemaker_runtime = boto3.client(
    'sagemaker-runtime',
    region_name=AWS_DEFAULT_REGION,
    aws_access_key_id=SAGEMAKER_ACCESS_KEY,
    aws_secret_access_key=SAGEMAKER_SECRET_KEY
)
s3_bucket = s3_download_session.resource('s3').Bucket(S3_BUCKET_NAME)


def get_today_dates():
    """Get today's and yesterday's dates in Bangkok timezone."""
    bangkok_tz = pytz.timezone('Asia/Bangkok')
    today = datetime.now(bangkok_tz).date()
    yesterday = today - timedelta(days=1)
    return yesterday, today

def get_today_start_utc():
    """Get start of today in Bangkok timezone, converted to UTC."""
    bangkok_tz = pytz.timezone('Asia/Bangkok')
    return datetime.now(bangkok_tz).replace(hour=0, minute=0, second=0, microsecond=0).astimezone(pytz.UTC)


def clean_landing_folders():
    """Remove all files in the landing folder."""
    landing_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/realtime/'
    if mssparkutils.fs.exists(landing_path):
        mssparkutils.fs.rm(landing_path, True)

def get_max_stamp():
    """Get the maximum SystemModstamp from the delta table or default to one hour ago."""
    table_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/TEMP_TABLE_INSPECTION/'
    try:
        df = spark.read.load(table_path, format='delta')
        max_stamp = df.agg(_max('Max_SystemModstamp').alias('Max_Stamp')).collect()[0]['Max_Stamp']
        return pytz.utc.localize(max_stamp)
    except:
        bangkok_tz = pytz.timezone('Asia/Bangkok')
        return (datetime.now(bangkok_tz).replace(hour=0, minute=0, second=0, microsecond=0)
                .astimezone(pytz.UTC) - timedelta(hours=1))

def clean_delta_table(today_start_utc, max_stamp):
    """Clean delta table if max stamp is before today's start."""
    table_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/TEMP_TABLE_INSPECTION/'
    if max_stamp <= today_start_utc and mssparkutils.fs.exists(table_path):
        mssparkutils.fs.rm(table_path, True)
    else:
        print("Today's data exists, skipping delta table cleanup.")

def mount_storage():
    """Mount ADLS Gen2 storage to Synapse."""
    mssparkutils.fs.mount(
        'abfss://th-roojai@thsynstorage.dfs.core.windows.net/',
        '/mnt',
        {'linkedService': 'rj-synapse-WorkspaceDefaultStorage'}
    )
    return mssparkutils.fs.getMountPath('/mnt')

def get_dir_content(path):
    """Recursively list all files in a directory."""
    base_files = mssparkutils.fs.ls(path)
    subdir_files = [get_dir_content(p.path) for p in base_files if p.isDir and p.path != path]
    flat_subdir_files = [p for subdir in subdir_files for p in subdir]
    return base_files + flat_subdir_files

def download_file_with_retry(bucket, key, dest, retries=0, max_retries=3):
    """Download a file from S3 with retries."""
    if retries > max_retries:
        print(f'Failed to download {key} after {max_retries} retries.')
        return
    try:
        bucket.download_file(key, dest)
    except Exception as e:
        print(f'Error downloading {key}: {e}. Retrying...')
        download_file_with_retry(bucket, key, dest, retries + 1)


def dict_to_json(data_dict):
    """Convert dictionary to JSON string."""
    try:
        return json.dumps(data_dict, indent=4)
    except (TypeError, ValueError) as e:
        print(f'Error converting to JSON: {e}')
        return None

def ensure_all_endpoints():
    """Ensure both SageMaker endpoints are ready or create them if they don't exist."""
    # Define the endpoints and their configuration names
    endpoints = [
        (SAGEMAKER_ENDPOINT_NAME_DAMAGE_DETECTION, SAGEMAKER_ENDPOINT_CONFIG_DAMAGE_DETECTION),
        (SAGEMAKER_ENDPOINT_NAME_OCR, SAGEMAKER_ENDPOINT_CONFIG_OCR)
    ]

    # Track the status of each endpoint
    endpoints_ready = [False, False]

    while not all(endpoints_ready):
        for i, (endpoint_name, endpoint_config_name) in enumerate(endpoints):
            if endpoints_ready[i]:
                continue

            try:
                response = sagemaker_client.describe_endpoint(EndpointName=endpoint_name)
                print(f'Endpoint Status for {endpoint_name}: {response["EndpointStatus"]}')
                if response['EndpointStatus'] == 'InService':
                    endpoints_ready[i] = True
            except:
                print(f'Creating SageMaker endpoint: {endpoint_name}...')
                sagemaker_client.create_endpoint(
                    EndpointName=endpoint_name,
                    EndpointConfigName=endpoint_config_name
                )
            
            time.sleep(5)

        # Sleep for a short duration to avoid overwhelming the API
        time.sleep(60)


def get_vehicle_inspection_ids(today):
    """Retrieve unique vehicle inspection IDs to process."""
    landing_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/realtime/inspection_ids/'
    files = get_dir_content(landing_path)
    timestamps = [datetime.strptime(file.name.split('_Ids')[0], '%Y-%m-%dT%H:%M:%SZ') for file in files]
    latest_timestamp = max(timestamps)
    latest_file = [f.path for f in files if datetime.strftime(latest_timestamp, '%Y-%m-%dT%H:%M:%SZ') in f.path][0]

    df_veh_insp_ids = spark.read.parquet(latest_file).groupBy('WhatId').agg(_max('SystemModstamp').alias('Max_SystemModstamp'))

    table_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/TEMP_TABLE_INSPECTION/'
    if DeltaTable.isDeltaTable(spark, table_path):
        table = spark.read.load(table_path, format='delta').groupBy('WhatId').agg(_max('Max_SystemModstamp').alias('Max_SystemModstamp'))
        changed_ids = table.join(df_veh_insp_ids, 'WhatId', 'full_outer').select(
            coalesce(table.WhatId, df_veh_insp_ids.WhatId).alias('WhatId'),
            table.Max_SystemModstamp.alias('Old_Stamp'),
            df_veh_insp_ids.Max_SystemModstamp.alias('New_Stamp'),
            ((table.Max_SystemModstamp.isNotNull()) & (df_veh_insp_ids.Max_SystemModstamp.isNotNull()) &
             (table.Max_SystemModstamp != df_veh_insp_ids.Max_SystemModstamp)).cast('int').alias('Is_Changed'),
            (table.Max_SystemModstamp.isNull()).cast('int').alias('Is_New')
        ).filter((col('Is_Changed') == 1) | (col('Is_New') == 1))
        return [row.WhatId for row in changed_ids.collect()], df_veh_insp_ids
    return [row.WhatId for row in df_veh_insp_ids.collect()], df_veh_insp_ids


def get_vehicle_inspection_details(today):
    """Retrieve unique vehicle inspection IDs to process."""
    landing_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/realtime/inspection_data/'
    files = get_dir_content(landing_path)
    timestamps = [datetime.strptime(file.name.split('_data')[0], '%Y-%m-%dT%H:%M:%SZ') for file in files]
    latest_timestamp = max(timestamps)
    latest_file = [f.path for f in files if datetime.strftime(latest_timestamp, '%Y-%m-%dT%H:%M:%SZ') in f.path][0]

    df_veh_insp_details = spark.read.parquet(latest_file))

    return df_veh_insp_details


def setup_inspection_folders(today, inspection_id, mount_path, job_id):
    """Set up folders for inspection data."""
    base_path = f'file:{mount_path}/Jobs/DamageDetection/Inspections/{today}/{today}/{inspection_id}'
    for folder in ['', 'Predictions', 'Resized']:
        folder_path = f'{base_path}/{folder}' if folder else base_path
        if mssparkutils.fs.exists(folder_path):
            mssparkutils.fs.rm(folder_path, True)
        mssparkutils.fs.mkdirs(folder_path)


def download_inspection_images(inspection_id, today, mount_path, job_id):
    """Download inspection images from S3."""
    destination_folder = f'Jobs/DamageDetection/Inspections/{today}/{today}/{inspection_id}'
    files_list = [obj for obj in s3_bucket.objects.filter(Prefix=inspection_id)]
    mssparkutils.fs.mkdirs(f'file:{mount_path}/{destination_folder}')

    for obj in files_list:
        dest_path = os.path.join(f'/synfs/notebook/{job_id}/mnt', destination_folder, obj.key.split('/')[-1])
        download_file_with_retry(s3_bucket, obj.key, dest_path)


def create_prediction_images(df, inspection_id, today, mount_path, job_id):
    """Create images with prediction overlays."""
    dict_classes = {0: 'dent', 1: 'scratch', 2: 'crack', 3: 'glass shatter', 4: 'lamp broken', 5: 'tire flat'}
    mounted_path = f'/synfs/notebook/{job_id}/mnt/Jobs/DamageDetection/Inspections/{today}/{today}/{inspection_id}'

    if df.empty :
        return pd.DataFrame()

    # Clean df if corrupted files
    df_cleaned = df[(df['ExifData'] != 'Empty / Corrupted File') & (df['ExifData'] != 'No file extension' )]

    for i, row in df_cleaned.iterrows():
        img_path = row['img_resized']
        orig_imag_path = row['FilePath']

        img_name = row['FileName']
        #preds = row['Response'] if row['Response'] else {'predictions': [{'boxes': [], 'classes': [], 'scores': []}]}
        #print(row['Response'])
        try :
            preds = json.loads(row['Response']) if row['Response'] else {'predictions': [{'boxes': [], 'classes': [], 'scores': []}]}
        except Exception as e:
            print(e)
            print('wrong format : ', row['Response'])
        

        boxes = [[float(x) for x in box] for box in preds['predictions'][0]['boxes']]
        classes = preds['predictions'][0]['classes']
        scores = [float(x) for x in preds['predictions'][0]['scores']]

        img = cv2.imread(img_path)
        if img_path.endswith('.heic'):
            img_pil = Image.open(img_path).convert('RGB')
            img = np.array(img_pil)[:, :, ::-1].copy()

        result = img.copy()
        for idx, box in enumerate(boxes):
            xA, yA, xB, yB = map(int, box)
            cv2.rectangle(result, (xA, yA), (xB, yB), (0, 0, 255), 2)
            if idx < len(classes) and idx < len(scores):
                #class_name = dict_classes.get(classes[idx], 'Unknown')
                class_name = classes[idx]
                cv2.putText(result, f'{class_name}: {scores[idx]:.2f}', (xA, yA - 3),
                           cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, (0, 0, 255), 1)
                cv2.putText(result, f'{class_name}: {scores[idx]:.2f}', (xA, yB + 10),
                           cv2.FONT_HERSHEY_COMPLEX_SMALL, 0.6, (255, 0, 0), 1)

        new_path = os.path.join(mounted_path, 'Predictions', f'{os.path.splitext(img_name)[0]}_predictions.jpg')
        cv2.imwrite(new_path, result)

    return df.drop(columns=['img_resized'], errors='ignore')


def upload_to_s3(df, inspection_id, today, mount_path, job_id):
    """Upload prediction images to S3."""
    mounted_path = f'/synfs/notebook/{job_id}/mnt/Jobs/DamageDetection/Inspections/{today}/{today}/{inspection_id}'

    if df.empty :
        return

    # Clean df if corrupted files
    df_cleaned = df[(df['ExifData'] != 'Empty / Corrupted File') & (df['ExifData'] != 'No file extension' )]

    for _, row in df_cleaned.iterrows():
        filename = row['FileName']
        orig_imag_path = row['FilePath']

        predicted_path = os.path.join(mounted_path, 'Predictions', f'{os.path.splitext(filename)[0]}_predictions.jpg')
        s3_key = f'AI_{inspection_id}/AI_{filename}'
        s3_upload_client.upload_file(predicted_path, S3_BUCKET_NAME, s3_key)


def save_to_delta_table(df, today, job_id):
    """Save processed data to Delta table."""
    if df.empty :
        return

    spark_df = spark.createDataFrame(df)
    spark_df = spark_df.withColumn('FilePath', regexp_replace('FilePath', f'/synfs/notebook/{job_id}/mnt',
                                                             'abfss://th-roojai@thsynstorage.dfs.core.windows.net'))
    spark_df = spark_df.withColumn('ExifData', spark_df.ExifData.cast('string'))
    spark_df = spark_df.selectExpr(
        '*',
        f'"{S3_BUCKET_NAME}" as s3_bucket_prediction',
        f'"{today}" as inspection_date',
        'from_utc_timestamp(current_timestamp(), "Asia/Bangkok") as prediction_date',
        '1 as UploadedToS3',
        '"No Resizing before sending to model" as Parameters',
        '"LIVE Mode" as PredictionMode',
        '"15.0" as ModelVersion',
        '"Coming Soon..." as Metadata',
        '"Coming Soon..." as CarColor',
        '"Coming Soon..." as CarPlate'
    )

    table_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Silver/AI/ai_damage_photo_inspection'
    if spark._jsparkSession.catalog().tableExists('AI.ai_damage_photo_inspection'):
        spark_df.write.format('delta').mode('APPEND').option('path', table_path).option('mergeSchema', 'true').save()
    else:
        spark_df.write.format('delta').mode('Overwrite').option('path', table_path).saveAsTable('AI.ai_damage_photo_inspection')



def process_images(inspection_id: str, today: str, mount_path: str,  job_id: str, df_vehicle_inspection_details : DataFrame) -> pd.DataFrame:
    """
    Process inspection images for predictions and quality checks:
    - Walks the inspection directory
    - Reads tags from any JSON tag files
    - Computes image metrics (blur, BRISQUE, resolution, brightness)
    - Extracts EXIF (HEIC and common formats)
    - Resizes and saves a JPEG copy
    - Invokes SageMaker endpoints (Damage Detection + OCR when applicable)
    - Computes inspection validation status and returns a DataFrame

    Parameters
    ----------
    inspection_id : str
        Vehicle inspection identifier.
    today : str
        Date partition (e.g., '2025-09-24'). NOTE: previously code used `{today}/{today}` path; this version uses a single `{today}`.
    mount_path : Optional[str]
        Base mount path. If None, will attempt to resolve via mssparkutils.fs.getMountPath('/mnt').
    job_id : str
        Job identifier used in root path resolution.

    Returns
    -------
    pd.DataFrame
        Results for each image, plus aggregated inspection status.
    """

    def _read_tags_from_json(json_path: str) -> Dict[str, str]:
        """Return mapping {basename -> normalized tag string} from one JSON file."""
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                tags_data = json.load(f)
            tags_dict = tags_data.get("tags", {})
        except Exception:
            return {}

        transformed = {}
        for key, values in tags_dict.items():
            tags_filename = key.split('/')[-1]
            filtered_values = [v.lower()
                               for v in values
                               if v and v.lower() not in ('uploaded by customer', 'upload by intermediary')]
            if filtered_values:
                transformed[tags_filename] = ', '.join(filtered_values)
        return transformed


    def _read_image_cv2_or_pil(path: str) -> Optional[np.ndarray]:
        """Read an image as BGR numpy array."""
        try:
            img = cv2.imread(path)
            if img is not None:
                return img
        except Exception:
            pass
        try:
            pil_img = Image.open(path)
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        except Exception:
            print('couldnt open image with either CV2 or PIL')
            return None


    def _compute_image_metrics_bgr(img_bgr: np.ndarray) -> Tuple[float, int, int, float]:
        grey = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(grey, cv2.CV_64F).var())
        h, w = img_bgr.shape[:2]
        brightness = float(np.mean(img_bgr))
        return blur_var, w, h, brightness


    def _compute_brisque(img_bgr: np.ndarray, model_path: str, range_path: str) -> Optional[float]:
        try:
            score = cv2.quality.QualityBRISQUE_compute(img_bgr, model_path, range_path)
            # cv2 returns a tuple/list-like
            return float(score[0])
        except Exception:
            return None


    def _read_exif_from_heic(path: str) -> Optional[str]:
        try:
            heif_file = pyheif.read_heif(path)
            exif_data: Dict[str, Any] = {}
            for metadata in heif_file.metadata:
                # strip the 6-byte TIFF header prefix often present
                file_stream = BytesIO(metadata['data'][6:])
                tags = exifread.process_file(file_stream, details=False)
                exif_data.update({k: str(v) for k, v in tags.items()})
            return json.dumps(exif_data)
        except Exception:
            return None


    def _read_exif_from_common(path: str) -> Optional[str]:
        
        def serialize_exif_data(exif_dict):
            """Convert EXIF data to JSON-friendly format."""
            json_data = {}
            for key, value in exif_dict.items():
                json_data[key] = str(value) if not isinstance(value, (str, int, float, bool)) else value
            return json_data

        # Correct usage of exif lib: pass file bytes
        try:
            img_exif = exif.Image(path)
            if img_exif.has_exif:
                with contextlib.redirect_stdout(io.StringIO()):
                    exif_data = img_exif.get_all()
                # serialize to strings to be JSON-safe
                #exif_data_dict = serialize_exif_data(exif_data)
                return json.dumps(exif_data)
            return None
        except Exception:
            return None


    def _get_pred(d: Dict[str, Any], key: str, subkey: str) -> str:
        try:
            return d[key][0][subkey]
        except Exception:
            return ''



    print(inspection_id)

    # Check Salesforce Data
    df_vehicle_inspection_details = df_vehicle_inspection_details.filter(df["Id"] == inspection_id)
    if df_vehicle_inspection_details.isEmpty() :
        return pd.DataFrame
    else :
        odometer_sf = int(df_vehicle_inspection_details.collect()[0]['Odometer_reading__c'])
        carplate_sf = df_vehicle_inspection_details.collect()[0]['Car_plate_number__c']
        year_manufacture_sf = int(df_vehicle_inspection_details.collect()[0]['Name'].split('/')[-1].strip())

    print(odometer_sf,carplate_sf,year_manufacture_sf)



    # ---------- Path setup ---------
    root_dir = os.path.join(
            mount_path,
            "Jobs",
            "DamageDetection",
            "Inspections",
            f"{today}",
            f"{today}",
            inspection_id
        )


    # ---------- Collect files & tags ----------
    exts = {'.png', '.tif', '.tiff', '.jpg', '.jpeg', '.heic', '.jfif'}
    list_pictures = []


    # accumulate all JSON-derived tags across tree to avoid scoping bugs
    tags_lookup: Dict[str, str] = {}



    for root, _, filenames in os.walk(root_dir):
        # Skip folders
        if ('Predictions' in root) or ('Resized' in root):
            continue


        # Pass 1: aggregate tags from any JSONs
        for filename in filenames:
            if filename.lower().endswith(".json"):
                json_path = os.path.join(root, filename)
                tags_lookup.update(_read_tags_from_json(json_path))


        # Pass 2: collect files
        for filename in filenames:
            file_path = os.path.join(root, filename)
            base, ext = os.path.splitext(filename)
            tag = tags_lookup.get(filename)  # based on basename
            if ext.lower() in exts:
                list_pictures.append((inspection_id, filename, file_path, tag))
            elif ext == '':
                # keep extension-less files, they’ll be marked and skipped downstream
                list_pictures.append((inspection_id, filename, file_path, tag))



    df = pd.DataFrame(list_pictures, columns=['Vehicle_Inspection_ID', 'FileName', 'FilePath', 'Salesforce_tag'])

    if df.empty:
        return pd.DataFrame()


    VALID_VIEWS = {'front', 'back', 'left', 'right', 'front_left', 'front_right', 'back_left', 'back_right', 'odometer', 'engine', 'roof', 'zoomed'}
    OCR_VIEWS = {'front', 'back', 'front_left', 'front_right', 'back_left', 'back_right', 'odometer'}


    for i, row in df.iterrows():
        try : 
            img_path = row['FilePath']
            img_name = row['FileName']
            base, ext = os.path.splitext(img_name)
            is_heic = ext.lower() == '.heic'


            # Basic file check
            try:
                if os.stat(img_path).st_size == 0:
                    df.at[i, 'ExifData'] = 'Empty / Corrupted File'
                    continue
            except Exception:
                df.at[i, 'ExifData'] = 'Empty / Corrupted File'
                continue


            # if ext == '':
            #     df.at[i, 'ExifData'] = 'No file extension'
            #     continue


            # Load image
            img_bgr = None
            pil_img = None


            if is_heic:
                try:
                    pil_img = Image.open(img_path)
                    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                except Exception:
                    print(Exception)
                    print('couldnt open .heic file')
            else:
                img_bgr = _read_image_cv2_or_pil(img_path)



            # Metrics
            blur, width, height, brightness = _compute_image_metrics_bgr(img_bgr)
            df.at[i, 'Blur'] = blur
            df.at[i, 'Width'] = int(width)
            df.at[i, 'Height'] = int(height)
            df.at[i, 'Brightness'] = brightness


            # BRISQUE (best effort)
            # load model
            brisque_model_path = os.path.join(mount_path, "Jobs", "DamageDetection", "cv2_brisque_template", "brisque_model_live.yml")
            brisque_range_path = os.path.join(mount_path, "Jobs", "DamageDetection", "cv2_brisque_template", "brisque_range_live.yml")
            # Compute score
            brisque = _compute_brisque(img_bgr, brisque_model_path, brisque_range_path)
            if brisque is not None:
                df.at[i, 'Brisque_score'] = brisque


            # EXIF
            if is_heic:
                exif_json = _read_exif_from_heic(img_path)
            else:
                exif_json = _read_exif_from_common(img_path)
            df.at[i, 'ExifData'] = exif_json  # can be None


            # b64 Encode + size guard
            while True:
                if is_heic:
                    im_file = BytesIO()
                    try:
                        pil_img.save(im_file, format='JPEG')
                    except:
                        pil_img = pil_img.convert('RGB')
                        pil_img.save(im_file, format='JPEG')
                    img_bytes = im_file.getvalue()
                else:
                    img_bytes = cv2.imencode('.jpg', img_bgr)[1]

                img_b64 = base64.b64encode(img_bytes).decode('ascii')
                request_data = {'instances': [{'key': 1, 'b64': img_b64}]}
                request = json.dumps(request_data)

                if request.__sizeof__() < 20 * 1024 * 1024:  # 20 MB
                    break

                print(f'Resizing {img_name} (-5%)')
                ratio = 0.95
                if is_heic:
                    w, h = img_bgr.size
                    img_bgr = img_bgr.resize((int(w * ratio), int(h * ratio)), Image.LANCZOS)
                else:
                    h, w = img_bgr.shape[:2]
                    img_bgr = cv2.resize(img_bgr, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_AREA)


            # Save resized image alongside
            resized_path = os.path.join(root_dir, "Resized", f'{os.path.splitext(img_name)[0]}_resized.jpg')
            im = Image.open(BytesIO(base64.b64decode(img_b64)))
            try:
                im.save(resized_path, 'JPEG')
            except:
                im = im.convert('RGB')
                im.save(resized_path, 'JPEG')
            df.at[i, 'img_resized'] = resized_path



            # ---- Invoke SageMaker: Model 1 ----
            response_dict1: Dict[str, Any] = {}
            for attempt in range(3):
                try:
                    resp = sagemaker_runtime.invoke_endpoint(
                        EndpointName=SAGEMAKER_ENDPOINT_NAME_DAMAGE_DETECTION,
                        Body=request,
                        ContentType='application/json'
                    )
                    response_str = resp['Body'].read().decode('utf-8')
                    # normalize to JSON
                    response_dict1 = json.loads(response_str.replace("'", '"'))
                    break
                except Exception as e:
                    print(f'Model1 - Prediction failed - Attempt {attempt+1} for {img_name}: {e}')
                    # backoff
                    time.sleep(3)
            else:
                response_dict1 = {'Model1': 'Failed after multiple attempts'}




            # ---- Invoke SageMaker: Model 2 (OCR) when applicable ----
            try:
                view_prediction = response_dict1['view_classifier'][0]['class_predicted']
                if view_prediction in OCR_VIEWS:
                    request2_data = {'instances': [{'key': 1, 'view_classifier_prediction': view_prediction, 'b64': img_b64}]}
                    request2 = json.dumps(request2_data)
                    for attempt in range(3):
                        try:
                            resp2 = sagemaker_runtime.invoke_endpoint(
                                EndpointName=SAGEMAKER_ENDPOINT_NAME_OCR,
                                Body=request2,
                                ContentType='application/json'
                            )
                            response_str2 = resp2['Body'].read().decode('utf-8')
                            response_dict2 = json.loads(response_str2.replace("'", '"'))
                            response_dict1.update(response_dict2)
                            break
                        except Exception as e:
                            print(f'Model2 - Prediction failed - Attempt {attempt+1} for {img_name}: {e}')
                            time.sleep(3)
                    else:
                        response_dict1.update({"Model2": "Failed after multiple attempts"})
            except Exception:
                response_dict1.update({"Model2": "Did not run because no classifier prediction ?"})

            # Store final fused response as JSON string
            df.at[i, 'Response'] = json.dumps(response_dict1, ensure_ascii=False)
        except Exception as e :
            print(inspection_id, ' : Problem with --> ',img_name)
            print(e)



    # ---------- Extract model fields ----------
    for i, row in df.iterrows():
        exifdata = row['ExifData']
        if exifdata == 'Empty / Corrupted File': #in ('Empty / Corrupted File', 'No file extension'):
            continue
        try:
            preds = json.loads(row['Response'])
        except Exception:
            preds = {}


        df.at[i, 'classifier_view'] = _get_pred(preds, 'view_classifier', 'class_predicted')
        df.at[i, 'Odometer'] = _get_pred(preds, 'odometer', 'value')
        df.at[i, 'car_plate'] = _get_pred(preds, 'car_plate', 'code')
        df.at[i, 'car_visibility'] = _get_pred(preds, 'car_visibility', 'class_predicted')


        # Damages flag
        try:
            has_boxes = len(preds['predictions'][0]['boxes']) >= 1
            df.at[i, 'damages'] = 'Yes' if has_boxes else 'No'
        except Exception:
            df.at[i, 'damages'] = ''



    # ---------- Inspection Validation ----------
    Inspection_status: List[Tuple[str, str]] = []


    # Control Point 1: integrity & extension
    if 'Empty / Corrupted File' in df['ExifData'].values:
        Inspection_status.append(('File_integrity', 'Failed'))
    if 'No file extension' in df['ExifData'].values:
        Inspection_status.append(('File_extension', 'Failed'))


    # Clean corrupted/extension-less for subsequent checks
    df_cleaned = df[
        (df['ExifData'] != 'Empty / Corrupted File') 
        #& (df['ExifData'] != 'No file extension')
    ].copy()


    # Subset: tagged
    df_tagged = df_cleaned[df_cleaned['Salesforce_tag'].notnull()].copy()


    # Resolution checks (only if tagged exist)
    if not df_tagged.empty:
        if any(h < 1080 for h in df_tagged['Height'].dropna().astype(int)):
            Inspection_status.append(('Height', 'Failed'))
        else:
            Inspection_status.append(('Height', 'Success'))

        if any(w < 1080 for w in df_tagged['Width'].dropna().astype(int)):
            Inspection_status.append(('Width', 'Failed'))
        else:
            Inspection_status.append(('Width', 'Success'))


    # Control Point 2: mandatory pictures
    front = back = left = right = odo = engine = roof = 0
    front_visible = back_visible = left_visible = right_visible = 0


    for idx, row in df_cleaned.iterrows():
        view = row['classifier_view'].lower()
        visible = (row['car_visibility'].lower() == 'visible')
        tag = row['Salesforce_tag']

        # Exact cardinal views
        if view == 'front':
            front += 1
            if visible: 
                front_visible += 1
        elif view == 'back':
            back += 1
            if visible: 
                back_visible += 1
        elif view == 'left':
            left += 1
            if visible: 
                left_visible += 1
        elif view == 'right':
            right += 1
            if visible: 
                right_visible += 1
        elif view == 'odometer':
            odo += 1
        elif view == 'engine':
            engine += 1
        elif view == 'roof':
            roof += 1
        elif tag is not None:
            if 'back' in tag.lower() and view == 'back left':
                back += 1
                if visible: back_visible += 1
            if 'left' in tag.lower() and view == 'back left':
                left += 1
                if visible: left_visible += 1
            if 'front' in tag.lower() and view == 'front left':
                front += 1
                if visible: front_visible += 1
            if 'left' in tag.lower() and view == 'front left':
                left += 1
                if visible: left_visible += 1
            if 'back' in tag.lower() and view == 'back right':
                back += 1
                if visible: back_visible += 1
            if 'right' in tag.lower() and view == 'back right':
                right += 1
                if visible: right_visible += 1
            if 'front' in tag.lower() and view == 'front right':
                front += 1
                if visible: front_visible += 1
            if 'right' in tag.lower() and view == 'front right':
                right += 1
                if visible: right_visible += 1


    if front > 0 and back > 0 and left > 0 and right > 0 and odo > 0 and engine > 0 and roof > 0:
        # Filter invalid OCR outputs then check for presence (>=1), not variety
        df_plate_ok = df_cleaned[(df_cleaned['car_plate'] != 'Problem while reading Plate') &
                                 (df_cleaned['car_plate'] != '')]
        df_odo_ok = df_cleaned[(df_cleaned['Odometer'] != 'Problem while reading odometer') &
                               (df_cleaned['Odometer'] != '')]


        if df_odo_ok['Odometer'].nunique() >= 1 and df_plate_ok['car_plate'].nunique() >= 1:
            Inspection_status.append(('Mandatory_pictures', 'Success'))
        else:
            Inspection_status.append(('Mandatory_pictures', 'Failed'))
    else:
        Inspection_status.append(('Mandatory_pictures', 'Failed'))



    # Control Point 3: Tag matching with tokens
    front_tag = back_tag = left_tag = right_tag = odo_tag = engine_tag = roof_tag = 0
    mix_left = mix_right = 0

    for idx, rrow in df_cleaned.iterrows():
        tag = row['Salesforce_tag']
        view = (row['classifier_view'] or '').lower()
        if not tag or not view:
            continue

        if 'front' in tag.lower() and 'front' in view:
            front_tag += 1
        elif 'back' in tag.lower() and 'back' in view:
            back_tag += 1
        elif 'left' in tag.lower() and 'left' in view:
            left_tag += 1
        elif 'right' in tag.lower() and 'right' in view:
            right_tag += 1
        elif 'odometer' in tag.lower() and 'odometer' in view:
            odo_tag += 1
        elif 'engine' in tag.lower() and 'engine' in view:
            engine_tag += 1
        elif 'roof' in tag.lower() and 'roof' in view:
            roof_tag += 1
        elif 'left' in tag.lower() and 'right' in view:
            mix_left += 1
        elif 'right' in tag.lower() and 'left' in view:
            mix_right += 1


    if (front_tag > 0 and back_tag > 0 and left_tag > 0 and right_tag > 0 and
        odo_tag > 0 and engine_tag > 0 and roof_tag > 0):
        Inspection_status.append(('Tag_matching', 'Success'))
    elif (mix_left > 0 and mix_right > 0 and front_tag > 0 and back_tag > 0 and
          odo_tag > 0 and engine_tag > 0 and roof_tag > 0):
        Inspection_status.append(('Tag_matching', 'Success'))
    else:
        Inspection_status.append(('Tag_matching', 'Failed'))


    # Control Point 4: Damages
    try:
        count_damages = df_cleaned[
            (df_cleaned['damages'] == 'Yes') &
            (df_cleaned['classifier_view'].isin(list(VALID_VIEWS)))
        ].shape[0]
    except Exception:
        count_damages = 0


    if count_damages >= 1:
        Inspection_status.append(('Damages', 'Failed'))
        # Upsert into delta table
        updatesDf = spark.sql(f'''select "{inspection_id}" as vehicle_inspection_id''')
        deltaTable = DeltaTable.forName(spark, "AI.ai_inspection_status")
        (deltaTable.alias('Deltatable')
                    .merge(updatesDf.alias('updates'),
                            'Deltatable.vehicle_inspection_id = updates.vehicle_inspection_id')
                    .whenNotMatchedInsertAll()
                    .execute())
    else:
        Inspection_status.append(('Damages', 'Success'))


    # Control Point 5: Car visibility
    if left_visible > 0 and right_visible > 0 and back_visible > 0 and front_visible > 0:
        Inspection_status.append(('car_visibility', 'Success'))
    else:
        Inspection_status.append(('car_visibility', 'Failed'))


    # Control Point 6 : Odometer & car plate Matching with Salesforce data

    final_odometer = None

    if df_cleaned[(df_cleaned['Odometer'] != 'Problem while reading odometer') & (df_cleaned['Odometer'] != '')]['Odometer'].nunique() != 1 :
        Inspection_status.append(('Odometer_matching', 'Failed'))
    else :
        # create mileage ranges
        odometer_ocr_value = list(df_cleaned[(df_cleaned['Odometer'] != 'Problem while reading odometer') & (df_cleaned['Odometer'] != '')]['Odometer'].unique())[0]
        car_age = datetime.today().year - year_manufacture_sf
        mileage_ranges_size = car_age * 5000

        mileage_ranges_lower_bound = [0] + [mileage_ranges_size + 1 + mileage_ranges_size * i for i in range(0, 20)]
        mileage_ranges_upper_bound = [mileage_ranges_size * i for i in range(1, 22)]
        mileage_ranges = list(zip(mileage_ranges_lower_bound,mileage_ranges_upper_bound))

        # if exceed maximum range, keep last value
        if odometer_ocr_value > mileage_ranges[-1][1] :
            matching_value = mileage_ranges[-1][1]
            # check if match
            if odometer_sf == matching_value : 
                final_odometer = odometer_ocr_value
                Inspection_status.append(('Odometer_matching', 'Success'))
        # find matching range
        else :
            for item in mileage_ranges : 
                if item[0] <= odometer_ocr_value <= item[1] :
                    matching_value = item[1]
                    # check if match
                    if odometer_sf == matching_value : 
                        final_odometer = odometer_ocr_value
                        Inspection_status.append(('Odometer_matching', 'Success'))
                        break
        
        if final_odometer is None :
            Inspection_status.append(('Odometer_matching', 'Failed'))


    final_carplate = None

    if df_cleaned[(df_cleaned['car_plate'] != 'Problem while reading Plate') & (df_cleaned['car_plate'] != '')].empty:
        Inspection_status.append(('carplate_matching', 'Failed'))
    else :
        carplate_ocr_values = list(df_cleaned[(df_cleaned['car_plate'] != 'Problem while reading Plate') & (df_cleaned['car_plate'] != '')]['car_plate'].unique())

        for carplate_ocr_value in carplate_ocr_values :
            if carplate_ocr_value == carplate_sf :
                Inspection_status.append(('Car_plate_matching', 'Success'))
                final_carplate = carplate_ocr_value
                break

        if final_carplate is None : 
            Inspection_status.append(('Car_plate_matching', 'Failed'))
        





    # Final status consolidation
    failed_checks = [item[0] for item in Inspection_status if item[1] == 'Failed']
    if failed_checks:
        status = 'Failed : ' + ', '.join(failed_checks)
    else:
        temp_df = spark.sql(f'''select vehicle_inspection_id from ai.ai_inspection_status where vehicle_inspection_id = "{inspection_id}"''')
        if temp_df.count() >= 1:
            status = 'Failed : Damage detected during previous processings'
        else:
            status = 'Success'


    df['Inspection_status'] = status



    damageDetails = [
        {
            "imageClass": f"{row['classifier_view']}",
            "imageUrl": f"https://{S3_BUCKET_NAME}.s3.ap-northeast-1.amazonaws.com/AI_{inspection_id}/AI_{row['filename']}",
            "damageClass" : f"{json.loads(row['Response']).get('predictions')[0].get('boxes') if json.loads(row['Response']).get('predictions')[0].get('boxes') else None}",
            "carPart" : f""
        } for row in df[(df['damages'] ='Yes') & (df['classifier_view'].isin(list(VALID_VIEWS))]
    ]
    

    odometer_value = df[df["Odometer"].notna()]["Odometer"].unique()[0] if len(df[df["Odometer"].notna()]["Odometer"].unique()) == 1 else None
    carPlate_value = df[df["car_plate"].notna()]["car_plate"].unique()[0] if len(df[df["car_plate"].notna()]["car_plate"].unique()) == 1 else None


    inspection_output = {
        "inspectionId": f"{inspection_id}",
        "success": True if status == 'Success' else False,
        "result": {
            "carPlate": f"{final_carplate}",
            "odometer": final_odometer ,
            "damageDetected": True if count_damages >= 1 else False,
            "damageDetails": damageDetails,
            "inspectionDate": f"{datetime.now(pytz.timezone('Asia/Bangkok'))}",
            "inspectorAIModel": f"{modelNameVersion}"
        },
        "notes":f"{status}"
    }


    api_output = {
        "inspections": [
            inspection_output
        ]
    }

    df['api_output'] = json.dumps(api_output)
    
    return df

def main():
    """Main execution loop for real-time photo inspection AI."""
    tz = ZoneInfo('Asia/Bangkok')
    start_time = time_(7, 50)
    end_time = time_(20, 10)

    # Initial setup
    clean_landing_folders()
    today_start_utc = get_today_start_utc()
    max_stamp = get_max_stamp()
    clean_delta_table(today_start_utc, max_stamp)
    time.sleep(65)  # Wait before starting

    mount_path = mount_storage()
    job_id = mssparkutils.env.getJobId()
    yesterday, today = get_today_dates()
    ensure_all_endpoints()

    while True:
        current_time = datetime.now(tz).time()
        if current_time >= end_time:
            print('Exiting: Reached end time (8:00 PM Bangkok).')
            break
        if current_time < start_time:
            print('Waiting: Before start time (7:50 AM Bangkok).')
            time.sleep(60)
            continue

        print(f'Processing at {datetime.now(tz).strftime("%H:%M:%S")} Bangkok time')
        inspection_ids, df_veh_insp_ids = get_vehicle_inspection_ids(today)
        vehicle_inspection_details = get_vehicle_inspection_details()
        unique_ids = set(inspection_ids)
        print(f'New Vehicle Inspection IDs: {unique_ids}')

        if sagemaker_client.describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME_DAMAGE_DETECTION)['EndpointStatus'] == 'InService' and sagemaker_client.describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME_OCR)['EndpointStatus'] == 'InService':
            for inspection_id in unique_ids:
                if sagemaker_client.describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME_DAMAGE_DETECTION)['EndpointStatus'] == 'InService' and sagemaker_client.describe_endpoint(EndpointName=SAGEMAKER_ENDPOINT_NAME_OCR)['EndpointStatus'] == 'InService':

                    setup_inspection_folders(today, inspection_id, mount_path, job_id)
                    download_inspection_images(inspection_id, today, mount_path, job_id)
                    df = process_images(inspection_id, today, mount_path, job_id, vehicle_inspection_details)
                    df = create_prediction_images(df, inspection_id, today, mount_path, job_id)
                    upload_to_s3(df, inspection_id, today, mount_path, job_id)
                    save_to_delta_table(df, today, job_id)

                    # Clean up Resized folder
                    resized_path = f'file:{mount_path}/Jobs/DamageDetection/Inspections/{today}/{today}/{inspection_id}/Resized'
                    if mssparkutils.fs.exists(resized_path):
                        mssparkutils.fs.rm(resized_path, True)

                    # Log processed IDs in logging table
                    Logging_table_path = 'abfss://th-roojai@thsynstorage.dfs.core.windows.net/Jobs/DamageDetection/TEMP_TABLE_INSPECTION/'

                    df_veh_insp_ids.filter(f"WhatId == '{inspection_id}'") \
                    .write.format('delta').mode('append').option("mergeSchema", "true") \
                    .save(Logging_table_path)


                else : 
                    print('endpoint not in service')
                    break
        else :
            print('endpoint not in service')
            break


        time.sleep(20)

main()
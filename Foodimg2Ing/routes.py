from flask import render_template, url_for, flash, redirect, request
from Foodimg2Ing import app
from Foodimg2Ing.output import output
import os
from werkzeug.utils import secure_filename

# Configure allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/', methods=['GET'])
def home():
    return render_template('home.html')

@app.route('/about', methods=['GET'])
def about():
    return render_template('about.html')

@app.route('/', methods=['POST', 'GET'])
def predict():
    try:
        # Check if file was uploaded
        if 'imagefile' not in request.files:
            flash('No file uploaded!', 'error')
            return redirect(url_for('home'))
        
        imagefile = request.files['imagefile']
        
        # Check if file was actually selected
        if imagefile.filename == '':
            flash('No file selected!', 'error')
            return redirect(url_for('home'))
        
        # Check if file type is allowed
        if not allowed_file(imagefile.filename):
            flash('Invalid file type! Please upload an image file.', 'error')
            return redirect(url_for('home'))
        
        # Secure the filename to prevent directory traversal attacks
        filename = secure_filename(imagefile.filename)
        
        # Create the directory path
        upload_dir = os.path.join(app.root_path, 'static', 'images', 'demo_imgs')
        
        # Create directory if it doesn't exist
        os.makedirs(upload_dir, exist_ok=True)
        
        # Create the full image path
        image_path = os.path.join(upload_dir, filename)
        
        # Save the uploaded image
        imagefile.save(image_path)
        
        # Create the URL path for the template
        img = "/images/demo_imgs/" + filename
        
        # Process the image and get results
        title, ingredients, recipe = output(image_path)
        
        return render_template('predict.html', title=title, ingredients=ingredients, recipe=recipe, img=img)
    
    except Exception as e:
        flash(f'An error occurred while processing the image: {str(e)}', 'error')
        return redirect(url_for('home'))

@app.route('/sample/<samplefoodname>')
def predictsample(samplefoodname):
    try:
        # Secure the filename
        safe_filename = secure_filename(samplefoodname)
        
        # Create the sample images directory if it doesn't exist
        sample_dir = os.path.join(app.root_path, 'static', 'images')
        os.makedirs(sample_dir, exist_ok=True)
        
        # Create the image file path
        imagefile = os.path.join(sample_dir, safe_filename + ".jpg")
        
        # Check if the sample image exists
        if not os.path.exists(imagefile):
            flash(f"Sample image {safe_filename}.jpg not found!", "error")
            return redirect(url_for('home'))
        
        # Create the URL path for the template
        img = "/images/" + safe_filename + ".jpg"
        
        # Process the image and get results
        title, ingredients, recipe = output(imagefile)
        
        return render_template('predict.html', title=title, ingredients=ingredients, recipe=recipe, img=img)
    
    except Exception as e:
        flash(f'An error occurred while processing the sample image: {str(e)}', 'error')
        return redirect(url_for('home'))

# Image Captioning System - Setup Guide

This project consists of a Flask backend API and a React frontend that work together to generate image captions using deep learning.

## Project Structure

```
.
├── app.py                    # Flask backend API
├── requirements.txt          # Python dependencies
├── tokenizer.pickle          # Tokenizer for caption generation
├── outputs_encoder.weights.h5  # Encoder model weights
├── outputs_decoder.weights.h5  # Decoder model weights
└── vision-narrator/          # React frontend
    ├── src/
    │   ├── lib/api.ts        # API configuration
    │   ├── pages/
    │   └── components/
    └── package.json
```

## Backend Setup (Flask)

### 1. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Flask Server

```bash
python app.py
```

The Flask server will run on `http://localhost:5000` by default.

### 3. API Endpoints

- `GET /api/health` - Health check
- `GET /api/languages` - Get supported languages
- `POST /api/predict` - Generate caption (requires `image` file and optional `language` form field)
- `GET /api/static/<filename>` - Serve static files (images/audio)

## Frontend Setup (React)

### 1. Navigate to Frontend Directory

```bash
cd vision-narrator
```

### 2. Install Dependencies

```bash
npm install
# or
yarn install
```

### 3. Configure API URL (Optional)

Create a `.env` file in the `vision-narrator` directory:

```env
VITE_API_URL=http://localhost:5000
```

If not set, it defaults to `http://localhost:5000`.

### 4. Run Development Server

```bash
npm run dev
# or
yarn dev
```

The React app will run on `http://localhost:8080` by default.

## Usage

1. **Start Backend**: Run `python app.py` in the root directory
2. **Start Frontend**: Run `npm run dev` in the `vision-narrator` directory
3. **Open Browser**: Navigate to `http://localhost:8080`
4. **Upload Image**: Click or drag & drop an image
5. **Select Language**: Choose a language from the dropdown (optional)
6. **View Caption**: The generated caption will appear with audio playback option

## Features

- ✅ Image caption generation using deep learning
- ✅ Multi-language support (18 languages)
- ✅ Text-to-speech audio generation
- ✅ Real-time caption generation
- ✅ Modern React UI with animations
- ✅ Error handling and loading states

## Troubleshooting

### CORS Errors
If you see CORS errors, make sure:
- Flask backend has `flask-cors` installed
- Backend is running on the correct port
- Frontend API URL matches backend URL

### Model Files Missing
Ensure these files are in the root directory:
- `tokenizer.pickle`
- `outputs_encoder.weights.h5`
- `outputs_decoder.weights.h5`

### Port Conflicts
- Flask default: `5000`
- React default: `8080`
- Change ports in `app.py` (Flask) or `vite.config.ts` (React) if needed

## API Response Format

### Success Response
```json
{
  "success": true,
  "caption": "A dog playing in the park",
  "caption_en": "A dog playing in the park",
  "language": "en",
  "language_name": "English",
  "image_url": "/api/static/uuid.jpg",
  "audio_url": "/api/static/uuid.mp3"
}
```

### Error Response
```json
{
  "success": false,
  "error": "Error message here"
}
```


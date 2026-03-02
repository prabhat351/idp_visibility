# src/visual_processor.py - NEW FILE

"""
Visual Processing Module - Extracts visual features from PDF documents.
Handles layout analysis, visual patterns, and structural features.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)

# Optional imports with graceful fallback
try:
    from PIL import Image, ImageStat
    HAS_PIL = True
except ImportError:
    HAS_PIL = False
    logger.debug("PIL not installed. Some visual features disabled.")

try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False
    logger.debug("OpenCV not installed. Advanced visual features disabled.")


@dataclass
class VisualFeatures:
    """Container for extracted visual features."""
    # Page-level features
    page_images: List[np.ndarray] = field(default_factory=list)
    num_pages: int = 0
    
    # Layout features (fixed-size vector)
    layout_features: np.ndarray = field(default_factory=lambda: np.zeros(50))
    
    # Visual pattern features
    has_logo: bool = False
    has_signature: bool = False
    has_stamp: bool = False
    has_table: bool = False
    has_letterhead: bool = False
    
    # Geometric features
    margin_ratios: List[float] = field(default_factory=lambda: [0, 0, 0, 0])
    text_density: float = 0.0
    whitespace_ratio: float = 0.0
    
    # Additional metadata
    dominant_colors: List[Tuple[int, int, int]] = field(default_factory=list)
    avg_font_size_estimate: float = 12.0
    column_count_estimate: int = 1


class VisualProcessor:
    """Extract visual features from PDF documents."""
    
    def __init__(self, config: dict):
        self.config = config.get('visual', {})
        
        # Rendering settings
        self.render_dpi = self.config.get('render_dpi', 150)
        self.max_pages = self.config.get('max_pages', 5)
        self.target_size = tuple(self.config.get('image_size', [224, 224]))
        
        # Feature extraction settings
        self.extract_layout = self.config.get('extract_layout', True)
        self.detect_objects = self.config.get('detect_objects', True)
        
        # Check available libraries
        self._check_libraries()
    
    def _check_libraries(self) -> None:
        """Check which libraries are available."""
        self.has_fitz = False
        self.has_pdf2image = False
        self.fitz = None
        self.convert_from_path = None
        
        try:
            import fitz
            self.fitz = fitz
            self.has_fitz = True
            logger.debug("[OK] PyMuPDF available for visual processing")
        except ImportError:
            logger.debug("[X] PyMuPDF not available for visual processing")
        
        try:
            from pdf2image import convert_from_path
            self.convert_from_path = convert_from_path
            self.has_pdf2image = True
            logger.debug("[OK] pdf2image available")
        except ImportError:
            logger.debug("[X] pdf2image not available")
    
    def render_pages(self, pdf_path: Union[str, Path],
                     max_pages: int = None) -> List[np.ndarray]:
        """Render PDF pages to images."""
        pdf_path = Path(pdf_path)
        max_pages = max_pages or self.max_pages
        images = []
        
        if self.has_fitz:
            try:
                doc = self.fitz.open(str(pdf_path))
                for page_num in range(min(len(doc), max_pages)):
                    page = doc[page_num]
                    
                    # Render at specified DPI
                    mat = self.fitz.Matrix(self.render_dpi / 72, self.render_dpi / 72)
                    pix = page.get_pixmap(matrix=mat)
                    
                    # Convert to numpy array
                    img = np.frombuffer(pix.samples, dtype=np.uint8)
                    img = img.reshape(pix.height, pix.width, pix.n)
                    
                    # Convert to RGB if needed
                    if pix.n == 4:  # RGBA
                        img = img[:, :, :3]
                    elif pix.n == 1:  # Grayscale
                        img = np.stack([img.squeeze()] * 3, axis=-1)
                    
                    images.append(img)
                
                doc.close()
                
            except Exception as e:
                logger.warning(f"PyMuPDF rendering failed: {e}")
        
        elif self.has_pdf2image:
            try:
                poppler_path = os.environ.get('POPPLER_PATH')
                kwargs = {
                    'dpi': self.render_dpi,
                    'last_page': max_pages
                }
                if poppler_path:
                    kwargs['poppler_path'] = poppler_path
                
                pil_images = self.convert_from_path(str(pdf_path), **kwargs)
                
                for pil_img in pil_images:
                    img = np.array(pil_img)
                    if len(img.shape) == 2:  # Grayscale
                        img = np.stack([img] * 3, axis=-1)
                    images.append(img)
                    
            except Exception as e:
                logger.warning(f"pdf2image rendering failed: {e}")
        
        return images
    
    def extract_layout_features(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """Extract structural layout features from PDF."""
        pdf_path = Path(pdf_path)
        
        layout_info = {
            'text_blocks': [],
            'image_blocks': [],
            'margins': {'left': 0.1, 'right': 0.1, 'top': 0.1, 'bottom': 0.1},
            'column_structure': 1,
            'has_header': False,
            'has_footer': False,
            'table_regions': [],
        }
        
        if not self.has_fitz:
            return layout_info
        
        try:
            doc = self.fitz.open(str(pdf_path))
            if len(doc) == 0:
                doc.close()
                return layout_info
            
            page = doc[0]  # Analyze first page
            
            page_rect = page.rect
            page_width = page_rect.width
            page_height = page_rect.height
            
            if page_width == 0 or page_height == 0:
                doc.close()
                return layout_info
            
            # Get text blocks with positions
            try:
                blocks = page.get_text("dict")["blocks"]
            except Exception:
                blocks = []
            
            text_positions = []
            image_positions = []
            
            for block in blocks:
                bbox = block.get("bbox", (0, 0, 0, 0))
                
                if block.get("type") == 0:  # Text block
                    text_positions.append({
                        'x0': bbox[0] / page_width,
                        'y0': bbox[1] / page_height,
                        'x1': bbox[2] / page_width,
                        'y1': bbox[3] / page_height,
                    })
                elif block.get("type") == 1:  # Image block
                    image_positions.append({
                        'x0': bbox[0] / page_width,
                        'y0': bbox[1] / page_height,
                        'x1': bbox[2] / page_width,
                        'y1': bbox[3] / page_height,
                    })
            
            layout_info['text_blocks'] = text_positions
            layout_info['image_blocks'] = image_positions
            
            # Estimate margins
            if text_positions:
                left_positions = [b['x0'] for b in text_positions]
                right_positions = [b['x1'] for b in text_positions]
                top_positions = [b['y0'] for b in text_positions]
                bottom_positions = [b['y1'] for b in text_positions]
                
                layout_info['margins'] = {
                    'left': min(left_positions) if left_positions else 0.1,
                    'right': 1 - max(right_positions) if right_positions else 0.1,
                    'top': min(top_positions) if top_positions else 0.1,
                    'bottom': 1 - max(bottom_positions) if bottom_positions else 0.1,
                }
            
            # Detect header/footer
            header_blocks = [b for b in text_positions if b['y0'] < 0.1]
            footer_blocks = [b for b in text_positions if b['y1'] > 0.9]
            layout_info['has_header'] = len(header_blocks) > 0
            layout_info['has_footer'] = len(footer_blocks) > 0
            
            # Estimate column structure
            if text_positions:
                x_centers = [(b['x0'] + b['x1']) / 2 for b in text_positions]
                if len(x_centers) > 5:
                    left_cluster = sum(1 for x in x_centers if x < 0.4)
                    right_cluster = sum(1 for x in x_centers if x > 0.6)
                    if left_cluster > 3 and right_cluster > 3:
                        layout_info['column_structure'] = 2
            
            # Detect tables
            try:
                drawings = page.get_drawings()
                horizontal_lines = 0
                vertical_lines = 0
                
                for drawing in drawings:
                    for item in drawing.get("items", []):
                        if item[0] == "l":  # Line
                            p1, p2 = item[1], item[2]
                            if abs(p1.y - p2.y) < 2:
                                horizontal_lines += 1
                            elif abs(p1.x - p2.x) < 2:
                                vertical_lines += 1
                
                if horizontal_lines >= 3 and vertical_lines >= 2:
                    layout_info['table_regions'].append({
                        'detected': True,
                        'h_lines': horizontal_lines,
                        'v_lines': vertical_lines
                    })
            except Exception:
                pass
            
            doc.close()
            
        except Exception as e:
            logger.warning(f"Layout extraction failed: {e}")
        
        return layout_info
    
    def detect_visual_elements(self, image: np.ndarray) -> Dict[str, Any]:
        """Detect visual elements like logos, signatures, stamps."""
        detections = {
            'has_logo': False,
            'has_signature': False,
            'has_stamp': False,
            'has_letterhead': False,
        }
        
        if not HAS_CV2 or image is None or image.size == 0:
            return detections
        
        try:
            # Convert to grayscale
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            height, width = gray.shape
            
            # === LOGO DETECTION ===
            top_region = gray[:int(height * 0.15), :]
            _, binary_top = cv2.threshold(top_region, 200, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(binary_top, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                aspect_ratio = w / (h + 1e-6)
                
                if 1000 < area < 50000 and 0.3 < aspect_ratio < 3.0:
                    hull = cv2.convexHull(contour)
                    hull_area = cv2.contourArea(hull)
                    if hull_area > 0:
                        solidity = cv2.contourArea(contour) / hull_area
                        if solidity < 0.9:
                            detections['has_logo'] = True
                            break
            
            # === LETTERHEAD DETECTION ===
            top_content = cv2.countNonZero(binary_top)
            top_ratio = top_content / (binary_top.shape[0] * binary_top.shape[1])
            if detections['has_logo'] or top_ratio > 0.15:
                detections['has_letterhead'] = True
            
            # === SIGNATURE DETECTION ===
            bottom_region = gray[int(height * 0.7):, :]
            _, binary_bottom = cv2.threshold(bottom_region, 180, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(binary_bottom, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                area = w * h
                
                if 500 < area < 30000:
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        circularity = 4 * np.pi * cv2.contourArea(contour) / (perimeter ** 2)
                        if 0.01 < circularity < 0.3:
                            aspect = w / (h + 1e-6)
                            if 1.5 < aspect < 8:
                                detections['has_signature'] = True
                                break
            
            # === STAMP DETECTION ===
            try:
                circles = cv2.HoughCircles(
                    gray, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
                    param1=50, param2=30, minRadius=20, maxRadius=100
                )
                if circles is not None:
                    detections['has_stamp'] = True
            except Exception:
                pass
            
        except Exception as e:
            logger.debug(f"Visual element detection failed: {e}")
        
        return detections
    
    def extract_color_features(self, image: np.ndarray) -> Dict[str, Any]:
        """Extract color-based features."""
        features = {
            'dominant_colors': [],
            'is_color_document': False,
            'has_colored_elements': False,
        }
        
        if not HAS_PIL or image is None or image.size == 0:
            return features
        
        try:
            pil_image = Image.fromarray(image)
            pil_image = pil_image.resize((100, 100))
            
            stat = ImageStat.Stat(pil_image)
            
            if len(stat.stddev) >= 3:
                r_std, g_std, b_std = stat.stddev[:3]
                if abs(r_std - g_std) > 10 or abs(g_std - b_std) > 10:
                    features['is_color_document'] = True
            
            # Get dominant colors
            try:
                quantized = pil_image.quantize(colors=5)
                palette = quantized.getpalette()[:15]
                
                dominant_colors = []
                for i in range(0, 15, 3):
                    dominant_colors.append((palette[i], palette[i+1], palette[i+2]))
                
                features['dominant_colors'] = dominant_colors
                
                for color in dominant_colors:
                    r, g, b = color
                    if not (abs(r - g) < 20 and abs(g - b) < 20):
                        if 30 < (r + g + b) / 3 < 225:
                            features['has_colored_elements'] = True
                            break
            except Exception:
                pass
            
        except Exception as e:
            logger.debug(f"Color feature extraction failed: {e}")
        
        return features
    
    def compute_texture_features(self, image: np.ndarray) -> np.ndarray:
        """Compute texture features."""
        features = []
        
        if not HAS_CV2 or image is None or image.size == 0:
            return np.zeros(20, dtype=np.float32)
        
        try:
            if len(image.shape) == 3:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
            else:
                gray = image
            
            gray = cv2.resize(gray, (256, 256))
            
            # Basic statistics
            features.extend([
                np.mean(gray) / 255.0,
                np.std(gray) / 255.0,
                np.median(gray) / 255.0,
            ])
            
            # Edge density
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / edges.size
            features.append(edge_density)
            
            # Horizontal vs vertical edge ratio
            sobel_h = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
            sobel_v = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
            h_energy = np.sum(np.abs(sobel_h))
            v_energy = np.sum(np.abs(sobel_v))
            hv_ratio = h_energy / (v_energy + 1e-6)
            features.append(min(hv_ratio, 10.0) / 10.0)  # Normalize
            
            # Text density
            _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
            text_density = np.sum(binary > 0) / binary.size
            features.append(text_density)
            
            # Line features
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=50, maxLineGap=10)
            num_lines = len(lines) if lines is not None else 0
            features.append(min(num_lines, 100) / 100.0)
            
            # Grid pattern detection
            h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 1))
            v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 40))
            h_lines_morph = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
            v_lines_morph = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
            grid_score = (np.sum(h_lines_morph > 0) + np.sum(v_lines_morph > 0)) / binary.size
            features.append(grid_score)
            
            # Whitespace distribution
            grid_size = 4
            cell_h, cell_w = gray.shape[0] // grid_size, gray.shape[1] // grid_size
            whitespace_grid = []
            
            for i in range(grid_size):
                for j in range(grid_size):
                    cell = gray[i*cell_h:(i+1)*cell_h, j*cell_w:(j+1)*cell_w]
                    whitespace = np.sum(cell > 240) / cell.size
                    whitespace_grid.append(whitespace)
            
            features.extend([
                np.mean(whitespace_grid),
                np.std(whitespace_grid),
                np.max(whitespace_grid) - np.min(whitespace_grid),
            ])
            
            # Content bounding box aspect ratio
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                all_points = np.vstack(contours)
                x, y, w, h = cv2.boundingRect(all_points)
                content_aspect = w / (h + 1e-6)
                features.append(min(content_aspect, 3.0) / 3.0)
            else:
                features.append(0.5)
            
            # Pad to fixed size
            while len(features) < 20:
                features.append(0.0)
            features = features[:20]
            
        except Exception as e:
            logger.debug(f"Texture feature extraction failed: {e}")
            features = [0.0] * 20
        
        return np.array(features, dtype=np.float32)
    
    def _create_layout_vector(self, layout_info: Dict, visual_elements: Dict,
                              color_features: Dict) -> np.ndarray:
        """Create a fixed-size layout feature vector."""
        features = []
        
        # Margin features (4)
        margins = layout_info.get('margins', {})
        features.extend([
            margins.get('left', 0.1),
            margins.get('right', 0.1),
            margins.get('top', 0.1),
            margins.get('bottom', 0.1),
        ])
        
        # Structural features (6)
        features.extend([
            float(layout_info.get('has_header', False)),
            float(layout_info.get('has_footer', False)),
            float(layout_info.get('column_structure', 1)) / 3,
            len(layout_info.get('text_blocks', [])) / 50,
            len(layout_info.get('image_blocks', [])) / 10,
            len(layout_info.get('table_regions', [])) / 5,
        ])
        
        # Visual element features (5)
        features.extend([
            float(visual_elements.get('has_logo', False)),
            float(visual_elements.get('has_signature', False)),
            float(visual_elements.get('has_stamp', False)),
            float(visual_elements.get('has_letterhead', False)),
            float(color_features.get('is_color_document', False)),
        ])
        
        # Text block statistics (15)
        text_blocks = layout_info.get('text_blocks', [])
        if text_blocks:
            x_positions = [b['x0'] for b in text_blocks]
            y_positions = [b['y0'] for b in text_blocks]
            widths = [b['x1'] - b['x0'] for b in text_blocks]
            heights = [b['y1'] - b['y0'] for b in text_blocks]
            
            features.extend([
                np.mean(x_positions), np.std(x_positions), np.min(x_positions),
                np.mean(y_positions), np.std(y_positions),
                np.mean(widths), np.std(widths), np.max(widths),
                np.mean(heights), np.std(heights),
                len(text_blocks) / 50,
            ])
        else:
            features.extend([0.5, 0, 0, 0.5, 0, 0.5, 0, 0.5, 0.1, 0, 0])
        
        # Pad to fixed size (30)
        while len(features) < 30:
            features.append(0)
        
        return np.array(features[:30], dtype=np.float32)
    
    def extract_all_features(self, pdf_path: Union[str, Path]) -> VisualFeatures:
        """Extract all visual features from a PDF."""
        pdf_path = Path(pdf_path)
        
        # Render pages
        page_images = self.render_pages(pdf_path)
        
        if not page_images:
            return VisualFeatures()
        
        # Extract layout features
        layout_info = self.extract_layout_features(pdf_path)
        
        # Detect visual elements from first page
        visual_elements = self.detect_visual_elements(page_images[0])
        
        # Extract color features
        color_features = self.extract_color_features(page_images[0])
        
        # Compute texture features
        texture_features = self.compute_texture_features(page_images[0])
        
        # Combine into layout feature vector
        layout_vector = self._create_layout_vector(layout_info, visual_elements, color_features)
        
        # Combine all features
        combined_features = np.concatenate([layout_vector, texture_features])
        
        return VisualFeatures(
            page_images=page_images,
            num_pages=len(page_images),
            layout_features=combined_features,
            has_logo=visual_elements['has_logo'],
            has_signature=visual_elements['has_signature'],
            has_stamp=visual_elements['has_stamp'],
            has_table=len(layout_info.get('table_regions', [])) > 0,
            has_letterhead=visual_elements['has_letterhead'],
            margin_ratios=[
                layout_info['margins']['left'],
                layout_info['margins']['right'],
                layout_info['margins']['top'],
                layout_info['margins']['bottom'],
            ],
            text_density=texture_features[5] if len(texture_features) > 5 else 0,
            whitespace_ratio=1 - (texture_features[5] if len(texture_features) > 5 else 0),
            dominant_colors=color_features['dominant_colors'],
            avg_font_size_estimate=12.0,
            column_count_estimate=layout_info['column_structure'],
        )
    
    def preprocess_for_cnn(self, images: List[np.ndarray],
                           target_size: Tuple[int, int] = None) -> np.ndarray:
        """Preprocess images for CNN input."""
        target_size = target_size or self.target_size
        processed = []
        
        for img in images:
            if img is None or img.size == 0:
                processed.append(np.zeros((target_size[0], target_size[1], 3), dtype=np.float32))
                continue
            
            if HAS_CV2:
                resized = cv2.resize(img, target_size)
                normalized = resized.astype(np.float32) / 255.0
                
                # ImageNet standardization
                mean = np.array([0.485, 0.456, 0.406])
                std = np.array([0.229, 0.224, 0.225])
                standardized = (normalized - mean) / std
                
                processed.append(standardized)
            elif HAS_PIL:
                pil_img = Image.fromarray(img)
                pil_img = pil_img.resize(target_size)
                normalized = np.array(pil_img).astype(np.float32) / 255.0
                processed.append(normalized)
            else:
                processed.append(np.zeros((target_size[0], target_size[1], 3), dtype=np.float32))
        
        if not processed:
            return np.zeros((1, target_size[0], target_size[1], 3), dtype=np.float32)
        
        return np.stack(processed, axis=0)
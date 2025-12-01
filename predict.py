import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tf_keras as keras
from deepface import DeepFace
import warnings
warnings.filterwarnings('ignore')

# Configurations
IMG_SIZE = 128
MODEL_PATH = 'models/best_face_recognition_model.keras'
PREDICT_DIR = 'imgs/predict'
OUTPUT_DIR = 'results'

# Classes will be automatically detected from the model.
CLASSES = []

def detect_emotion(image_path):
    """Detects emotion using DeepFace."""
    try:
        result = DeepFace.analyze(
            img_path=image_path,
            actions=['emotion'],
            enforce_detection=False
        )
        
        if isinstance(result, list):
            result = result[0]
        
        dominant_emotion = result['dominant_emotion']
        emotion_scores = result['emotion']
        
        return dominant_emotion, emotion_scores
    except Exception as e:
        print(f"Erro ao detectar emoção: {e}")
        return "desconhecida", {}


def predict_person_and_emotion(model, image_path, save_dir=OUTPUT_DIR):
    """Predicts the person and emotion of the image."""
    img_name = os.path.basename(image_path)
    print(f"\nAnalisando: {img_name}")
    
    # Load and process image
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Erro: Não foi possível carregar a imagem!")
        return None
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    predictions = model.predict(img_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_person = CLASSES[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100
    
    sorted_probs = np.sort(predictions[0])[::-1]
    gap = (sorted_probs[0] - sorted_probs[1]) * 100
    entropy = -np.sum(predictions[0] * np.log(predictions[0] + 1e-10))
    
    # Determine color based on confidence (only for visual)
    if confidence >= 90:
        status = "MUITO ALTA"
        color = "darkgreen"
    elif confidence >= 70:
        status = "ALTA"
        color = "green"
    elif confidence >= 50:
        status = "MODERADA"
        color = "orange"
    else:
        status = "BAIXA"
        color = "red"
    
    print(f"\nRESULTADO:")
    print(f"   Classe predita: {predicted_person.upper()}")
    print(f"   Confiança: {confidence:.2f}%")
    print(f"   Status: {status}")
    
    print(f"\nMétricas Informativas:")
    print(f"      Gap 1ª-2ª: {gap:.2f}%")
    print(f"      Entropia: {entropy:.3f} (0=certeza, 1.1=incerteza)")
    
    print(f"\nProbabilidades de todas as classes:")
    for i, person in enumerate(CLASSES):
        prob = predictions[0][i]*100
        bar = '█' * int(prob / 5)
        symbol = "✓" if i == predicted_class_idx else " "
        print(f"      {symbol} {person:.<15} {prob:>6.2f}% {bar}")
    
    # Detect emotion
    print(f"\nDETECÇÃO DE EMOÇÃO:")
    dominant_emotion, emotion_scores = detect_emotion(image_path)
    
    emotion_translation = {
        'angry': 'raiva',
        'disgust': 'nojo',
        'fear': 'medo',
        'happy': 'feliz',
        'sad': 'triste',
        'surprise': 'surpresa',
        'neutral': 'neutro'
    }
    
    dominant_emotion_pt = emotion_translation.get(dominant_emotion, dominant_emotion)
    print(f"   Emoção dominante: {dominant_emotion_pt.upper()}")
    
    if emotion_scores:
        print(f"\n   Top 3 emoções:")
        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        for emotion, score in sorted_emotions:
            emotion_pt = emotion_translation.get(emotion, emotion)
            print(f"      {emotion_pt:.<15} {score:>6.2f}%")
    
    # Create detailed visualization with matplotlib
    fig = plt.figure(figsize=(18, 8))
    
    ax1 = plt.subplot(2, 3, 1)
    ax1.imshow(img_rgb)
    ax1.axis('off')
    ax1.set_title(f'Imagem Original\n{img_name}', fontsize=12, fontweight='bold')
    
    ax2 = plt.subplot(2, 3, 2)
    ax2.axis('off')
    
    result_text = f"""
    RESULTADO
    
    {predicted_person.upper()}
    
    Confiança: {confidence:.1f}%
    Gap: {gap:.1f}%
    Entropia: {entropy:.3f}
    
    Emoção: {dominant_emotion_pt.upper()}
    """
    
    ax2.text(0.5, 0.5, result_text, 
             transform=ax2.transAxes,
             fontsize=14,
             ha='center', va='center',
             bbox=dict(boxstyle='round,pad=1', facecolor=color, alpha=0.3),
             fontweight='bold')
    
    # Bar chart - Probabilities
    ax3 = plt.subplot(2, 3, 3)
    colors_bar = [color if i == predicted_class_idx else 'lightgray' for i in range(len(CLASSES))]
    bars = ax3.barh(CLASSES, predictions[0] * 100, color=colors_bar, edgecolor='black', linewidth=1.5)
    ax3.set_xlabel('Probabilidade (%)', fontsize=11)
    ax3.set_title('Probabilidades por Classe', fontsize=12, fontweight='bold')
    ax3.set_xlim(0, 100)
    ax3.grid(axis='x', alpha=0.3)
    
    for i, bar in enumerate(bars):
        width = bar.get_width()
        label = f'{width:.1f}%'
        if i == predicted_class_idx:
            label += ' ✓'
        ax3.text(width + 2, bar.get_y() + bar.get_height()/2, 
                label, ha='left', va='center', fontsize=10, fontweight='bold')
    
    # Pie chart
    ax4 = plt.subplot(2, 3, 4)
    colors_pie = ['green' if i == predicted_class_idx else 'lightcoral' for i in range(len(CLASSES))]
    explode = [0.1 if i == predicted_class_idx else 0 for i in range(len(CLASSES))]
    
    wedges, texts, autotexts = ax4.pie(predictions[0], 
                                         labels=CLASSES,
                                         autopct='%1.1f%%',
                                         colors=colors_pie,
                                         explode=explode,
                                         shadow=True,
                                         startangle=90)
    
    for text in texts:
        text.set_fontweight('bold')
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    
    ax4.set_title('Distribuição de Probabilidades', fontsize=12, fontweight='bold')
    
    # Emotions chart
    ax5 = plt.subplot(2, 3, 5)
    if emotion_scores:
        emotions_pt = [emotion_translation.get(e, e) for e in emotion_scores.keys()]
        scores = list(emotion_scores.values())
        
        colors_emotion = ['gold' if s == max(scores) else 'skyblue' for s in scores]
        bars_emotion = ax5.bar(emotions_pt, scores, color=colors_emotion, edgecolor='black', linewidth=1.5)
        
        ax5.set_ylabel('Probabilidade (%)', fontsize=11)
        ax5.set_title('Análise de Emoções', fontsize=12, fontweight='bold')
        ax5.set_ylim(0, 100)
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax5.grid(axis='y', alpha=0.3)
        
        for bar in bars_emotion:
            height = bar.get_height()
            ax5.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}%',
                    ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Model metrics
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    stats_text = f"""
    MÉTRICAS DA PREDIÇÃO
    
    Classe predita:
    {predicted_person.upper()}
    
    Confiança: {confidence:.1f}%
    2ª maior prob.: {sorted_probs[1]*100:.1f}%
    Gap: {gap:.1f}%
    
    Entropia: {entropy:.3f}
    (0 = certeza absoluta)
    (1.1 = incerteza máxima)
    
    Interpretação:
    """
    
    if confidence >= 90 and gap >= 50:
        stats_text += "Muito confiante"
    elif confidence >= 70 and gap >= 30:
        stats_text += "Confiante"
    elif confidence >= 50:
        stats_text += "Moderadamente confiante"
    else:
        stats_text += "Pouco confiante"
    
    ax6.text(0.1, 0.9, stats_text,
             transform=ax6.transAxes,
             fontsize=10,
             va='top',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # General title
    fig.suptitle(f'Análise Completa: {img_name}', 
                 fontsize=16, fontweight='bold', y=0.98)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    output_filename = os.path.join(save_dir, f'analysis_{os.path.splitext(img_name)[0]}.png')
    plt.savefig(output_filename, dpi=200, bbox_inches='tight')
    print(f"\nAnálise salva em: {output_filename}")
    plt.close()
    
    return {
        'filename': img_name,
        'predicted_person': predicted_person,
        'confidence': confidence,
        'gap': gap,
        'entropy': entropy,
        'all_probabilities': predictions[0].tolist(),
        'emotion': dominant_emotion_pt,
        'emotion_scores': emotion_scores
    }


def create_summary_report(results, save_dir=OUTPUT_DIR):
    """Creates a summary report of the predictions."""
    print("\nGERANDO RELATÓRIO RESUMIDO")
    
    if not results:
        print("Nenhum resultado para gerar relatório.")
        return
    
    # Create summary figure
    fig = plt.figure(figsize=(16, 10))
    
    # Table of results
    ax1 = plt.subplot(2, 2, 1)
    ax1.axis('off')
    
    table_data = []
    for r in results:
        table_data.append([
            r['filename'][:20],
            r['predicted_person'],
            f"{r['confidence']:.1f}%",
            r['emotion']
        ])
    
    table = ax1.table(cellText=table_data,
                     colLabels=['Imagem', 'Classe', 'Conf.', 'Emoção'],
                     cellLoc='left',
                     loc='center',
                     colWidths=[0.35, 0.25, 0.2, 0.2])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    
    # Color cells based on confidence
    for i, r in enumerate(results):
        if r['confidence'] >= 90:
            color = '#90EE90'  # Dark green
        elif r['confidence'] >= 70:
            color = '#98FB98'  # Light green
        elif r['confidence'] >= 50:
            color = '#FFD700'  # Yellow
        else:
            color = '#FFB6C1'  # Light pink
        
        table[(i+1, 2)].set_facecolor(color)
    
    ax1.set_title('Resumo de Todas as Predições', fontsize=14, fontweight='bold', pad=20)
    
    # Distribution of predictions by class
    ax2 = plt.subplot(2, 2, 2)
    person_counts = {}
    for r in results:
        person = r['predicted_person']
        person_counts[person] = person_counts.get(person, 0) + 1
    
    colors_map = {'bruna': '#FF6B6B', 'kaiky': '#4ECDC4', 'matheus': '#45B7D1', 'desconhecido': '#95A5A6'}
    colors = [colors_map.get(p, '#95A5A6') for p in person_counts.keys()]
    
    bars = ax2.bar(person_counts.keys(), person_counts.values(), 
                   color=colors, edgecolor='black', linewidth=2)
    ax2.set_ylabel('Quantidade de Predições', fontsize=11)
    ax2.set_title('Distribuição de Predições por Classe', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Distribution of emotions
    ax3 = plt.subplot(2, 2, 3)
    emotion_counts = {}
    for r in results:
        emotion = r['emotion']
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1
    
    ax3.pie(emotion_counts.values(), 
           labels=emotion_counts.keys(),
           autopct='%1.1f%%',
           colors=plt.cm.Set3.colors,
           startangle=90,
           shadow=True)
    ax3.set_title('Distribuição de Emoções Detectadas', fontsize=12, fontweight='bold')
    
    # General statistics
    ax4 = plt.subplot(2, 2, 4)
    ax4.axis('off')
    
    confidences = [r['confidence'] for r in results]
    gaps = [r['gap'] for r in results]
    entropies = [r['entropy'] for r in results]
    
    avg_confidence = np.mean(confidences)
    min_confidence = np.min(confidences)
    max_confidence = np.max(confidences)
    avg_gap = np.mean(gaps)
    avg_entropy = np.mean(entropies)
    
    high_conf = sum(1 for c in confidences if c >= 90)
    med_conf = sum(1 for c in confidences if 70 <= c < 90)
    low_conf = sum(1 for c in confidences if c < 70)
    
    stats_summary = f"""
    ESTATÍSTICAS GERAIS
    
    Total de imagens: {len(results)}
    
    Distribuição de confiança:
        Muito Alta (≥90%): {high_conf}
        Alta (70-90%): {med_conf}
        Baixa (<70%): {low_conf}
    
    Métricas médias:
      • Confiança: {avg_confidence:.1f}%
      • Gap: {avg_gap:.1f}%
      • Entropia: {avg_entropy:.3f}
    
    Intervalo de confiança:
      • Mínima: {min_confidence:.1f}%
      • Máxima: {max_confidence:.1f}%
    
    Predições por classe:
    """
    
    for person, count in sorted(person_counts.items()):
        percentage = (count / len(results)) * 100
        stats_summary += f"      • {person}: {count} ({percentage:.1f}%)\n"
    
    ax4.text(0.1, 0.9, stats_summary,
             transform=ax4.transAxes,
             fontsize=10,
             va='top',
             family='monospace',
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))
    
    plt.suptitle('Relatório Resumido - Decisões do Modelo', fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    summary_path = os.path.join(save_dir, 'summary_report.png')
    plt.savefig(summary_path, dpi=200, bbox_inches='tight')
    print(f"\nRelatório resumido salvo em: {summary_path}")
    plt.close()


def main():
    global CLASSES
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"Erro: Modelo não encontrado em '{MODEL_PATH}'")
        print("Execute 'python3 main.py' primeiro para treinar o modelo.")
        return
    
    # Load model
    print(f"\nCarregando modelo de: {MODEL_PATH}")
    try:
        model = keras.models.load_model(MODEL_PATH)
        print("Modelo carregado com sucesso!")
        
        # Detect classes automatically from the model
        num_classes = model.output_shape[-1]
        
        # Try to detect classes from the folder names
        possible_classes = ['bruna', 'kaiky', 'matheus', 'desconhecido']
        CLASSES = possible_classes[:num_classes]
        
        print(f"Classes detectadas: {CLASSES}")
        print(f"Total de classes: {num_classes}")
        
    except Exception as e:
        print(f"Erro ao carregar modelo: {e}")
        return
    
    # Check if predict folder exists
    if not os.path.exists(PREDICT_DIR):
        print(f"Erro: Pasta '{PREDICT_DIR}' não encontrada!")
        return
    
    # List images
    image_files = [f for f in os.listdir(PREDICT_DIR) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if not image_files:
        print(f"Nenhuma imagem encontrada em '{PREDICT_DIR}'")
        return
    
    # Test each image
    results = []
    for img_file in sorted(image_files):
        img_path = os.path.join(PREDICT_DIR, img_file)
        result = predict_person_and_emotion(model, img_path)
        if result:
            results.append(result)
    
    # Create summary report
    if results:
        create_summary_report(results)

if __name__ == "__main__":
    main()
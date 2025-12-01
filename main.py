import os
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tf_keras as keras
from tf_keras import layers
from tf_keras.preprocessing.image import ImageDataGenerator
from tf_keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, precision_score, recall_score, f1_score
from deepface import DeepFace
import warnings
warnings.filterwarnings('ignore')

IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS = 300
LEARNING_RATE = 0.005 

# Classes (people) - automatically detected including 'unknown' if it exists
CLASSES = []
NUM_CLASSES = 0

def extract_images_from_rar():
    """Checks if the imgs folder exists. If it doesn't, extract the imgs.rar file"""
    if not os.path.exists('imgs'):
        print("\nPasta 'imgs' não encontrada!")
        
        if not os.path.exists('imgs.rar'):
            print("Erro: Arquivo 'imgs.rar' não encontrado!")
            return False
        
        print("Descompactando imgs.rar...")
        try:
            # Try with unar (macOS/Linux)
            import subprocess
            result = subprocess.run(['unar', 'imgs.rar'], 
                                  capture_output=True, 
                                  text=True,
                                  timeout=60)
            
            if result.returncode == 0:
                print("Arquivo imgs.rar descompactado com sucesso!")
                return True
            else:
                # If unar fails, try with Python
                raise Exception("unar falhou, tentando método alternativo...")
                
        except Exception as e:
            print(f"Tentando método alternativo...")
            
            try:
                # Try with Python rarfile library
                import rarfile
                with rarfile.RarFile('imgs.rar') as rf:
                    rf.extractall('.')
                print("Arquivo imgs.rar descompactado com sucesso!")
                return True
                
            except ImportError:
                print("Erro: Biblioteca 'rarfile' não instalada.")
                print("Execute: pip install rarfile")
                return False
                
            except Exception as e2:
                print(f"Erro ao descompactar: {e2}")
                print("\nDescompacte manualmente o arquivo imgs.rar e tente novamente.")
                return False
    else:
        print("Pasta 'imgs' encontrada!")
        return True


def load_and_preprocess_data(data_dir='imgs'):
    """Loads and preprocesses images from the dataset"""
    global CLASSES, NUM_CLASSES
    
    print("\n[1] Carregando e pré-processando imagens...")
    
    # Detect classes automatically
    potential_classes = ['bruna', 'kaiky', 'matheus', 'desconhecido']
    CLASSES = []
    
    for person in potential_classes:
        person_path = os.path.join(data_dir, person)
        if os.path.exists(person_path):
            image_files = [f for f in os.listdir(person_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
            if len(image_files) > 0:
                CLASSES.append(person)
    
    if len(CLASSES) < 3:
        print(f"Erro: Apenas {len(CLASSES)} classes encontradas. Mínimo: 3")
        return None, None
    
    NUM_CLASSES = len(CLASSES)
    
    print(f"\n   Classes detectadas: {CLASSES}")
    if 'desconhecido' not in CLASSES:
        print(f"Sem classe 'desconhecido' - modelo pode ter dificuldade com rostos novos")
        print(f"Dica: Crie imgs/desconhecido/ com fotos de outras pessoas")
    
    images = []
    labels = []
    
    for idx, person in enumerate(CLASSES):
        person_path = os.path.join(data_dir, person)
        if not os.path.exists(person_path):
            print(f"Aviso: Pasta {person_path} não encontrada!")
            continue
            
        image_files = [f for f in os.listdir(person_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
        print(f"   - {person}: {len(image_files)} imagens")
        
        for img_file in image_files:
            img_path = os.path.join(person_path, img_file)
            
            # Load image
            img = cv2.imread(img_path)
            if img is None:
                continue
                
            # Convert to RGB
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Resize
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            # Normalize pixels to [0, 1]
            img = img.astype('float32') / 255.0
            
            images.append(img)
            labels.append(idx)
    
    X = np.array(images)
    y = np.array(labels)
    
    # Convert labels to one-hot encoding
    y = keras.utils.to_categorical(y, NUM_CLASSES)
    
    print(f"\n   Total de imagens carregadas: {len(X)}")
    print(f"   Shape dos dados: {X.shape}")
    print(f"   Shape dos labels: {y.shape}")
    
    return X, y


def create_cnn_model(input_shape=(IMG_SIZE, IMG_SIZE, 3)):
    """Creates CNN model for facial recognition""" 
    print("\n[2] Construindo modelo CNN com foco em APRENDIZADO...")
    
    model = keras.Sequential()
    
    # Convolutional Block 1 - MINIMUM DROPOUT
    model.add(layers.Conv2D(32, (3, 3), padding='same', activation='relu', 
                           input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(32, (3, 3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.15))
    
    # Convolutional Block 2 - MINIMUM DROPOUT
    model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(64, (3, 3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.2))
    
    # Convolutional Block 3 - MODERATE DROPOUT
    model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Conv2D(128, (3, 3), padding='same', activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(0.25))
    
    # Global Average Pooling
    model.add(layers.GlobalAveragePooling2D())
    
    # Dense Layers with REDUCED DROPOUT
    model.add(layers.Dense(256, activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.Dropout(0.3))
    
    model.add(layers.Dense(128, activation='relu'))
    model.add(layers.Dropout(0.3))
    
    # Output Layer
    model.add(layers.Dense(NUM_CLASSES, activation='softmax'))
    
    # Compile model with multiple metrics
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.Precision(name='precision'),
            keras.metrics.Recall(name='recall'),
            keras.metrics.AUC(name='auc'),
            keras.metrics.TopKCategoricalAccuracy(k=2, name='top_2_accuracy')
        ]
    )
    
    print("\nModelo compilado com sucesso!")
    print(f"Total de parâmetros: {model.count_params():,}")
    
    return model


def train_model(model, X_train, y_train, X_val, y_val):
    """Train the CNN model with data augmentation and class weights."""
    print("\n[3] Iniciando treinamento do modelo...")
    
    # Calculate class weights to balance unbalanced classes
    from sklearn.utils.class_weight import compute_class_weight
    
    # Convert one-hot back to labels to calculate weights
    y_train_labels = np.argmax(y_train, axis=1)
    
    # Calculate class weights
    class_weights_array = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(y_train_labels),
        y=y_train_labels
    )
    
    # Convert to dictionary
    class_weights = {i: weight for i, weight in enumerate(class_weights_array)}
    
    print(f"\nClass Weights Calculados (para balancear classes):")
    for i, class_name in enumerate(CLASSES):
        print(f"      {class_name}: {class_weights[i]:.3f}")
    
    # Data Augmentation VERY LOW
    datagen = ImageDataGenerator(
        rotation_range=8,
        width_shift_range=0.08,
        height_shift_range=0.08,
        horizontal_flip=True,
        zoom_range=0.08,
        fill_mode='nearest'
    )
    
    datagen.fit(X_train)
    
    # Callbacks OPTIMIZED
    callbacks = [
        # Save best model based on VAL_LOSS (more stable)
        ModelCheckpoint(
            'models/best_face_recognition_model.keras',
            monitor='val_loss',
            save_best_only=True,
            mode='min',
            verbose=1
        ),
        
        # Early Stopping with APPROPRIATE PATIENCE
        EarlyStopping(
            monitor='val_loss',
            patience=25,
            restore_best_weights=True,
            mode='min',
            min_delta=0.001,
            verbose=1
        ),
        
        # Reduce learning rate if stagnant
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.7,
            patience=8,
            min_lr=1e-4,
            verbose=1
        )
    ]
    
    # Train the model WITH CLASS WEIGHTS
    history = model.fit(
        datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1
    )
    
    print("\n   Treinamento concluído!")
    return history


def plot_training_history(history):
    """Generates training history graphs with overfitting analysis."""
    print("\n[4] Gerando gráficos de desempenho...")
    
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Accuracy
    ax1 = plt.subplot(3, 3, 1)
    ax1.plot(history.history['accuracy'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax1.plot(history.history['val_accuracy'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax1.set_title('Acurácia do Modelo', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Época')
    ax1.set_ylabel('Acurácia')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Overfitting analysis in accuracy
    train_acc = history.history['accuracy'][-1]
    val_acc = history.history['val_accuracy'][-1]
    gap_acc = abs(train_acc - val_acc)
    if gap_acc > 0.15:
        ax1.text(0.5, 0.05, f'Possível Overfitting (gap: {gap_acc:.2%})', 
                transform=ax1.transAxes, ha='center', color='red', fontweight='bold')
    elif gap_acc < 0.05:
        ax1.text(0.5, 0.05, f'Bom ajuste (gap: {gap_acc:.2%})', 
                transform=ax1.transAxes, ha='center', color='green', fontweight='bold')
    
    # 2. Loss
    ax2 = plt.subplot(3, 3, 2)
    ax2.plot(history.history['loss'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax2.plot(history.history['val_loss'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax2.set_title('Perda (Loss) do Modelo', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Época')
    ax2.set_ylabel('Loss')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Overfitting analysis in loss
    train_loss = history.history['loss'][-1]
    val_loss = history.history['val_loss'][-1]
    if val_loss > train_loss * 1.5:
        ax2.text(0.5, 0.95, f'Overfitting detectado', 
                transform=ax2.transAxes, ha='center', va='top', color='red', fontweight='bold')
    elif val_loss < train_loss * 1.1:
        ax2.text(0.5, 0.95, f'Bom ajuste', 
                transform=ax2.transAxes, ha='center', va='top', color='green', fontweight='bold')
    
    # 3. Precision
    ax3 = plt.subplot(3, 3, 3)
    ax3.plot(history.history['precision'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax3.plot(history.history['val_precision'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax3.set_title('Precisão (Precision)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('Época')
    ax3.set_ylabel('Precision')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Recall
    ax4 = plt.subplot(3, 3, 4)
    ax4.plot(history.history['recall'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax4.plot(history.history['val_recall'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax4.set_title('Recall (Sensibilidade)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Época')
    ax4.set_ylabel('Recall')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. AUC
    ax5 = plt.subplot(3, 3, 5)
    ax5.plot(history.history['auc'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax5.plot(history.history['val_auc'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax5.set_title('AUC (Area Under Curve)', fontsize=14, fontweight='bold')
    ax5.set_xlabel('Época')
    ax5.set_ylabel('AUC')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Top-2 Accuracy
    ax6 = plt.subplot(3, 3, 6)
    ax6.plot(history.history['top_2_accuracy'], label='Treino', linewidth=2, marker='o', markersize=4)
    ax6.plot(history.history['val_top_2_accuracy'], label='Validação', linewidth=2, marker='s', markersize=4)
    ax6.set_title('Top-2 Accuracy', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Época')
    ax6.set_ylabel('Top-2 Accuracy')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Gap between Training and Validation (Accuracy)
    ax7 = plt.subplot(3, 3, 7)
    acc_gap = [abs(t - v) for t, v in zip(history.history['accuracy'], history.history['val_accuracy'])]
    ax7.plot(acc_gap, linewidth=2, marker='o', markersize=4, color='purple')
    ax7.axhline(y=0.15, color='r', linestyle='--', label='Limiar de Overfitting (15%)')
    ax7.set_title('Gap Accuracy (Treino - Validação)', fontsize=14, fontweight='bold')
    ax7.set_xlabel('Época')
    ax7.set_ylabel('Gap Absoluto')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    ax7.fill_between(range(len(acc_gap)), 0, acc_gap, alpha=0.3, color='purple')
    
    # 8. Learning Rate over time
    ax8 = plt.subplot(3, 3, 8)
    if 'lr' in history.history:
        ax8.plot(history.history['lr'], linewidth=2, marker='o', markersize=4, color='orange')
        ax8.set_title('Learning Rate', fontsize=14, fontweight='bold')
        ax8.set_xlabel('Época')
        ax8.set_ylabel('Learning Rate')
        ax8.set_yscale('log')
        ax8.grid(True, alpha=0.3)
    
    # 9. Final Metrics Summary
    ax9 = plt.subplot(3, 3, 9)
    ax9.axis('off')
    
    final_metrics = f"""
    MÉTRICAS FINAIS
    
    Treino:
    • Accuracy: {history.history['accuracy'][-1]:.4f}
    • Precision: {history.history['precision'][-1]:.4f}
    • Recall: {history.history['recall'][-1]:.4f}
    • AUC: {history.history['auc'][-1]:.4f}
    
    Validação:
    • Accuracy: {history.history['val_accuracy'][-1]:.4f}
    • Precision: {history.history['val_precision'][-1]:.4f}
    • Recall: {history.history['val_recall'][-1]:.4f}
    • AUC: {history.history['val_auc'][-1]:.4f}
    
    Gap Accuracy: {gap_acc:.4f} ({gap_acc*100:.2f}%)
    
    Status: {'OVERFITTING' if gap_acc > 0.15 else 'BOM AJUSTE' if gap_acc < 0.05 else 'MONITORAR'}
    """
    
    ax9.text(0.1, 0.9, final_metrics, transform=ax9.transAxes, 
             fontsize=11, verticalalignment='top', family='monospace',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.suptitle('Análise Completa do Treinamento - Detecção de Overfitting', 
                 fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig('reports/training_history_detailed.png', dpi=300, bbox_inches='tight')
    print("   Gráficos detalhados salvos em 'reports/training_history_detailed.png'")
    plt.close()


def detect_emotion(image_path):
    """
    Detecta emoção usando DeepFace (modelo pré-treinado)
    """
    try:
        result = DeepFace.analyze(
            img_path=image_path,
            actions=['emotion'],
            enforce_detection=False
        )
        
        # DeepFace may return list or dict depending on the version
        if isinstance(result, list):
            result = result[0]
        
        dominant_emotion = result['dominant_emotion']
        emotion_scores = result['emotion']
        
        return dominant_emotion, emotion_scores
    except Exception as e:
        print(f"   Erro ao detectar emoção: {e}")
        return "desconhecida", {}


def predict_person_and_emotion(model, image_path, show_image=True):
    """
    Prediz quem é a pessoa na imagem e sua emoção
    """
    print(f"\n{'='*60}")
    print(f"Analisando imagem: {os.path.basename(image_path)}")
    print(f"{'='*60}")
    
    # Carregar e processar imagem para o modelo CNN
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print("Erro: Não foi possível carregar a imagem!")
        return
    
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    # Predizer pessoa
    predictions = model.predict(img_batch, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    predicted_person = CLASSES[predicted_class_idx]
    confidence = predictions[0][predicted_class_idx] * 100
    
    print(f"\nRECONHECIMENTO FACIAL:")
    print(f"   Pessoa identificada: {predicted_person.upper()}")
    print(f"   Confiança: {confidence:.2f}%")
    
    # Avaliar confiança
    if confidence < 50:
        print(f"ATENÇÃO: Confiança muito baixa! Modelo pode estar indeciso.")
    elif confidence < 70:
        print(f"Confiança moderada. Verificar resultado.")
    else:
        print(f"Boa confiança na predição!")
    
    print(f"\n   Probabilidades para todas as classes:")
    for i, person in enumerate(CLASSES):
        prob = predictions[0][i]*100
        bar = '█' * int(prob / 5)  # Barra visual
        print(f"      {person:.<15} {prob:>6.2f}% {bar}")
    
    # Detectar emoção usando DeepFace
    print(f"\nDETECÇÃO DE EMOÇÃO:")
    dominant_emotion, emotion_scores = detect_emotion(image_path)
    
    # Traduzir emoções para português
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
        print(f"\n   Pontuações de emoções (top 3):")
        sorted_emotions = sorted(emotion_scores.items(), key=lambda x: x[1], reverse=True)[:3]
        for emotion, score in sorted_emotions:
            emotion_pt = emotion_translation.get(emotion, emotion)
            print(f"      {emotion_pt:.<15} {score:>6.2f}%")
    
    # Salvar imagem com resultados (sempre salva, nunca exibe com plt.show())
    if show_image:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Imagem original com resultado
        ax1.imshow(img_rgb)
        ax1.axis('off')
        title1 = f"Pessoa: {predicted_person.upper()} ({confidence:.1f}%)\n"
        title1 += f"Emoção: {dominant_emotion_pt.upper()}"
        ax1.set_title(title1, fontsize=14, fontweight='bold', pad=15)
        
        # Gráfico de probabilidades
        colors = ['green' if i == predicted_class_idx else 'skyblue' for i in range(len(CLASSES))]
        bars = ax2.barh(CLASSES, predictions[0] * 100, color=colors)
        ax2.set_xlabel('Probabilidade (%)', fontsize=12)
        ax2.set_title('Probabilidades por Pessoa', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 100)
        
        # Adicionar valores nas barras
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax2.text(width + 2, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1f}%', ha='left', va='center', fontsize=11)
        
        plt.tight_layout()
        result_filename = f'result_{os.path.basename(image_path)}'
        plt.savefig(result_filename, dpi=200, bbox_inches='tight')
        print(f"\nResultado salvo em: {result_filename}")
        plt.close()  # Fecha sem exibir
    
    return predicted_person, confidence, dominant_emotion_pt, emotion_scores


def evaluate_model_detailed(model, X_train, y_train, X_val, y_val):
    """
    Avaliação detalhada do modelo com matriz de confusão e métricas por classe
    """
    print("AVALIAÇÃO DETALHADA DO MODELO")
    
    # Predictions
    y_train_pred = model.predict(X_train, verbose=0)
    y_val_pred = model.predict(X_val, verbose=0)
    
    # Convert from one-hot to classes
    y_train_true = np.argmax(y_train, axis=1)
    y_train_pred_classes = np.argmax(y_train_pred, axis=1)
    y_val_true = np.argmax(y_val, axis=1)
    y_val_pred_classes = np.argmax(y_val_pred, axis=1)
    
    # General metrics
    train_loss, train_acc, train_prec, train_rec, train_auc, train_top2 = model.evaluate(X_train, y_train, verbose=0)
    val_loss, val_acc, val_prec, val_rec, val_auc, val_top2 = model.evaluate(X_val, y_val, verbose=0)
    
    print(f"\nMÉTRICAS GERAIS:")
    print(f"\n{'Métrica':<20} {'Treino':<15} {'Validação':<15} {'Gap':<15}")
    print("-" * 65)
    print(f"{'Accuracy':<20} {train_acc:<15.4f} {val_acc:<15.4f} {abs(train_acc-val_acc):<15.4f}")
    print(f"{'Precision':<20} {train_prec:<15.4f} {val_prec:<15.4f} {abs(train_prec-val_prec):<15.4f}")
    print(f"{'Recall':<20} {train_rec:<15.4f} {val_rec:<15.4f} {abs(train_rec-val_rec):<15.4f}")
    print(f"{'AUC':<20} {train_auc:<15.4f} {val_auc:<15.4f} {abs(train_auc-val_auc):<15.4f}")
    print(f"{'Top-2 Accuracy':<20} {train_top2:<15.4f} {val_top2:<15.4f} {abs(train_top2-val_top2):<15.4f}")
    print(f"{'Loss':<20} {train_loss:<15.4f} {val_loss:<15.4f} {abs(train_loss-val_loss):<15.4f}")
    
    # Calcular F1-Score
    train_f1 = f1_score(y_train_true, y_train_pred_classes, average='weighted')
    val_f1 = f1_score(y_val_true, y_val_pred_classes, average='weighted')
    print(f"{'F1-Score (weighted)':<20} {train_f1:<15.4f} {val_f1:<15.4f} {abs(train_f1-val_f1):<15.4f}")
    
    # Análise de Overfitting/Underfitting
    print(f"\nDIAGNÓSTICO:")
    acc_gap = abs(train_acc - val_acc)
    
    if train_acc < 0.6 and val_acc < 0.6:
        print("UNDERFITTING DETECTADO")
        print("       - O modelo não está aprendendo adequadamente")
        print("       - Sugestões:")
        print("         • Reduzir dropout")
        print("         • Reduzir regularização L2")
        print("         • Treinar por mais épocas")
        print("         • Verificar qualidade dos dados")
    elif train_acc > 0.99 and val_acc > 0.99:
        print("OVERFITTING SEVERO DETECTADO!")
        print(f"       - Accuracy de treino: {train_acc:.2%}")
        print(f"       - Accuracy de validação: {val_acc:.2%}")
        print("       - Modelo MEMORIZOU os dados ao invés de aprender!")
        print("       - Sugestões URGENTES:")
        print("         • Aumentar dropout (já está alto, mas pode ser o dataset)")
        print("         • Aumentar data augmentation")
        print("         • Adicionar MUITO mais dados variados")
        print("         • Verificar se há data leakage")
        print("         • Reduzir complexidade do modelo ainda mais")
    elif acc_gap > 0.15:
        print("OVERFITTING DETECTADO")
        print(f"      - Gap de accuracy: {acc_gap:.2%}")
        print("       - Sugestões:")
        print("         • Aumentar dropout")
        print("         • Adicionar mais data augmentation")
        print("         • Coletar mais dados de treinamento")
        print("         • Usar regularização L1/L2 mais forte")
    elif train_acc > 0.85 and val_acc > 0.80 and acc_gap < 0.10:
        print("MODELO BEM AJUSTADO")
        print(f"       - Gap de accuracy: {acc_gap:.2%}")
        print("       - O modelo está generalizando bem!")
    else:
        print("MODELO REQUER AJUSTES")
        print(f"       - Accuracy de treino: {train_acc:.2%}")
        print(f"       - Accuracy de validação: {val_acc:.2%}")
        print(f"       - Gap: {acc_gap:.2%}")
    
    # Relatório de Classificação por Classe
    print(f"\nRELATÓRIO DE CLASSIFICAÇÃO (VALIDAÇÃO):")
    print("\n" + classification_report(y_val_true, y_val_pred_classes, 
                                       target_names=CLASSES, 
                                       digits=4))
    
    # Confusion Matrices
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Confusion Matrix - Validation
    cm_val = confusion_matrix(y_val_true, y_val_pred_classes)
    sns.heatmap(cm_val, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax1)
    ax1.set_title('Matriz de Confusão - Validação', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Verdadeiro')
    ax1.set_xlabel('Predito')
    
    # Normalized Confusion Matrix - Validation
    cm_val_norm = cm_val.astype('float') / cm_val.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_val_norm, annot=True, fmt='.2%', cmap='Greens', 
                xticklabels=CLASSES, yticklabels=CLASSES, ax=ax2)
    ax2.set_title('Matriz de Confusão Normalizada - Validação', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Verdadeiro')
    ax2.set_xlabel('Predito')
    
    plt.tight_layout()
    plt.savefig('reports/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("\n   Matrizes de confusão salvas em 'reports/confusion_matrix.png'")
    plt.close()
    
    # Class performance analysis
    print(f"\nDESEMPENHO POR CLASSE:")
    for i, class_name in enumerate(CLASSES):
        class_precision = precision_score(y_val_true, y_val_pred_classes, labels=[i], average='macro')
        class_recall = recall_score(y_val_true, y_val_pred_classes, labels=[i], average='macro')
        class_f1 = f1_score(y_val_true, y_val_pred_classes, labels=[i], average='macro')
        
        print(f"\n   {class_name.upper()}:")
        print(f"      Precision: {class_precision:.4f}")
        print(f"      Recall: {class_recall:.4f}")
        print(f"      F1-Score: {class_f1:.4f}")
        print(f"      Samples corretos: {cm_val[i, i]}/{cm_val[i].sum()}")

# Function to load saved model and make predictions
def load_model_and_predict(model_path, image_path):
    """Loads a saved model and makes predictions."""
    print("\nCarregando modelo salvo...")
    model = keras.models.load_model(model_path)
    print("Modelo carregado com sucesso!")
    
    predict_person_and_emotion(model, image_path)

def main():    
    # 0. Check and extract images if necessary
    if not extract_images_from_rar():
        print("\nNão foi possível acessar as imagens. Encerrando...")
        return None
    
    # 1. Load data
    X, y = load_and_preprocess_data('imgs')
    
    # 2. Split into training and validation
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=np.argmax(y, axis=1)
    )
    
    print(f"\nDivisão dos dados:")
    print(f"   - Treino: {len(X_train)} imagens")
    print(f"   - Validação: {len(X_val)} imagens")
    
    # 3. Create model
    model = create_cnn_model()
    
    # Show model summary
    print("\nARQUITETURA DO MODELO CNN")
    model.summary()
    
    # 4. Train model
    history = train_model(model, X_train, y_train, X_val, y_val)
    
    # 5. Evaluate model in detail
    evaluate_model_detailed(model, X_train, y_train, X_val, y_val)
    
    # 6. Plot training history
    plot_training_history(history)
    
    # 7. Save final model
    model.save('models/face_recognition_model_final.keras')
    print("\nModelo final salvo como 'face_recognition_model_final.keras'")
    
    # 8. Test with images from predict folder
    print("TESTANDO COM IMAGENS DA PASTA 'predict'")
    predict_dir = 'imgs/predict'
    if os.path.exists(predict_dir):
        test_images = [f for f in os.listdir(predict_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"\n   Encontradas {len(test_images)} imagens para teste")
        
        for img_file in test_images[:5]:  # Test with the first 5 images
            img_path = os.path.join(predict_dir, img_file)
            predict_person_and_emotion(model, img_path, show_image=True)
    
    return model

if __name__ == "__main__":
    trained_model = main()
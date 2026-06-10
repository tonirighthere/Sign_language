import streamlit as st
from config.config import WLASL_100_LABELS
import urllib.parse
import json
import os
import re

@st.cache_data
def load_dictionary():
    dict_path = os.path.join("weights", "dictionary.json")
    if os.path.exists(dict_path):
        try:
            with open(dict_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            word_to_urls = {}
            for entry in data:
                raw_word = entry["word"]
                url = entry["url"]
                clean_lbl = raw_word.lower().strip()
                clean_lbl = re.sub(r'\s*\(\d+\)\s*', '', clean_lbl)
                
                if clean_lbl not in word_to_urls:
                    word_to_urls[clean_lbl] = []
                if url not in word_to_urls[clean_lbl]:
                    word_to_urls[clean_lbl].append(url)
            return word_to_urls
        except Exception as e:
            st.error(f"Lỗi đọc file dictionary.json: {e}")
    return {}

def render_learning():
    st.subheader("📖 Học từ mới qua Video mẫu")
    # 1. State Management
    if "selected_word" not in st.session_state:
        st.session_state.selected_word = WLASL_100_LABELS[0]

    word = st.session_state.selected_word

    # 2. Display the Video Player at the top
    display_word_details(word, key_suffix="main")

    st.markdown("---")

    # 3. Alphabet filter bar
    alphabet_filters = ["ALL", "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "XYZ"]
    
    selected_letter = st.radio(
        "Lọc theo chữ cái:",
        alphabet_filters,
        horizontal=True,
        label_visibility="collapsed",
        key="alphabet_selector"
    )

    # 4. Search bar
    search_query = st.text_input("Tìm kiếm:", placeholder="🔍 Nhập từ tiếng Anh để tìm kiếm...", label_visibility="collapsed", key="search_input")

    # 5. Filter words based on selected letter and search query
    if selected_letter == "ALL":
        words_filtered = WLASL_100_LABELS
    elif selected_letter == "XYZ":
        words_filtered = [w for w in WLASL_100_LABELS if w.upper().startswith(('X', 'Y', 'Z'))]
    else:
        words_filtered = [w for w in WLASL_100_LABELS if w.upper().startswith(selected_letter)]

    if search_query:
        words_filtered = [w for w in words_filtered if search_query.lower() in w.lower()]

    # 6. Scrollable Word List
    st.markdown("**Danh sách từ vựng:**")
    if words_filtered:
        # Fixed-height scrollable container
        with st.container(height=280):
            for w in sorted(words_filtered):
                # Format exactly as shown in screenshot: "• CapitalizedWord (UPPERCASE)"
                formatted_label = f"• {w.capitalize()} ({w.upper()})"
                is_active = (w.lower() == word.lower())
                btn_type = "primary" if is_active else "secondary"
                
                if st.button(formatted_label, key=f"word_btn_{w}", use_container_width=True, type=btn_type):
                    st.session_state.selected_word = w.lower()
                    st.rerun()
    else:
        st.info("Không tìm thấy từ vựng nào khớp với bộ lọc.")

def display_word_details(word: str, key_suffix: str = "main"):
    st.markdown(f"<h2 style='color:#1f77b4; font-weight:700; margin-bottom:10px;'>Từ: {word.upper()}</h2>", unsafe_allow_html=True)
    
    # Check if we have pre-matched videos
    dictionary = load_dictionary()
    urls = dictionary.get(word.lower())
    
    if urls:
        # Play the first video by default, show others if available
        if len(urls) > 1:
            selected_url = st.selectbox("Chọn video biến thể:", urls, format_func=lambda u: f"Biến thể #{urls.index(u)+1}", key=f"select_{word}_{key_suffix}")
        else:
            selected_url = urls[0]
            
        st.video(selected_url)
        st.caption("💡 Mẹo: Bạn có thể giảm tốc độ phát (Playback Speed) trong cài đặt của video để nhìn rõ hơn.")
    else:
        st.info("ℹ️ Từ này chưa có sẵn video mẫu được map trong ứng dụng.")
        st.markdown(f"Bạn có thể tra cứu trực tiếp từ này trên website StartASL hoặc YouTube:")
        
        # External search links
        search_query_encoded = urllib.parse.quote(f"ASL sign {word}")
        startasl_search_url = f"https://www.startasl.com/?s={urllib.parse.quote(word)}"
        youtube_search_url = f"https://www.youtube.com/results?search_query={search_query_encoded}"
        
        col1, col2 = st.columns(2)
        with col1:
            st.link_button("🌐 Tìm trên StartASL", startasl_search_url, use_container_width=True)
        with col2:
            st.link_button("📺 Tìm trên YouTube", youtube_search_url, use_container_width=True)


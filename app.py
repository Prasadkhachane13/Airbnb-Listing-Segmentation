# from pathlib import Path

# import streamlit as st
# import pandas as pd
# import plotly.express as px
# import joblib

# st.set_page_config(page_title="Airbnb Listing Segmentation", page_icon="🏠", layout="wide", initial_sidebar_state="expanded")
# BASE_DIR = Path(__file__).resolve().parent
# DATA_DIR = BASE_DIR / "dataset"
# MODEL_DIR = BASE_DIR / "models"


# @st.cache_data
# def load_data():
#     return tuple(pd.read_csv(DATA_DIR / name) for name in (
#         "segmented_listings.csv", "cluster_profiles.csv", "model_evaluation.csv", "elbow_results.csv"
#     ))


# @st.cache_resource
# def load_models():
#     return tuple(joblib.load(MODEL_DIR / name) for name in (
#         "airbnb_pipeline.pkl", "metadata.pkl", "evaluation_metrics.pkl", "pca_2d.pkl"
#     ))


# try:
#     data, profiles, evaluation, elbow = load_data()
#     pipeline, metadata, metrics, pca = load_models()
# except Exception as error:
#     st.error(f"Unable to load project files: {error}")
#     st.stop()

# with st.sidebar:
#     st.title("🏠 Airbnb Analytics")
#     st.caption("Barcelona, Spain")
#     st.divider()
#     page = st.radio("Navigation", ["Home", "Data Analysis", "Clustering", "Prediction"])
#     st.divider()
#     st.subheader("Project Information")
#     st.write("Algorithm: K-Means")
#     st.write("Dimensionality Reduction: PCA")
#     st.write("Framework: Streamlit")
#     st.write("Dataset: Inside Airbnb")


# def home_page():
#     st.title("Barcelona Airbnb Listing Segmentation")
#     st.markdown("An unsupervised machine learning application for identifying Airbnb accommodation market segments.")
#     st.divider()
#     col1, col2, col3, col4 = st.columns(4)
#     col1.metric("Total Listings", f"{len(data):,}")
#     col2.metric("Average Price", f"{data['original_price'].mean():,.2f}")
#     col3.metric("Districts", data["location"].nunique())
#     col4.metric("Market Segments", metadata["number_of_clusters"])
#     st.subheader("Project Overview")
#     st.write("This project analyzes Airbnb listings in Barcelona using K-Means clustering to identify groups of properties with similar characteristics.")
#     st.subheader("Project Objectives")
#     st.markdown("""
# - Analyze Airbnb accommodation patterns.
# - Identify meaningful market segments.
# - Compare pricing, amenities and guest capacity.
# - Visualize clusters using PCA.
# - Predict market segments for new listings.
# """)
#     st.subheader("Market Segment Distribution")
#     counts = data["segment"].value_counts().reset_index()
#     counts.columns = ["Segment", "Listings"]
#     st.plotly_chart(px.pie(counts, names="Segment", values="Listings", hole=0.4), use_container_width=True)
#     st.subheader("Dataset Preview")
#     st.dataframe(data.head(10), use_container_width=True)
#     st.caption("Data source: Inside Airbnb — Barcelona, Spain")


# def analysis_page():
#     st.title("Exploratory Data Analysis")
#     st.write("Explore Airbnb listing characteristics using interactive filters and visualizations.")
#     col1, col2 = st.columns(2)
#     locations = col1.multiselect("Select Districts", sorted(data["location"].unique()), default=sorted(data["location"].unique()))
#     room_types = col2.multiselect("Select Room Types", sorted(data["room_type"].unique()), default=sorted(data["room_type"].unique()))
#     filtered = data[data["location"].isin(locations) & data["room_type"].isin(room_types)]
#     if filtered.empty:
#         st.warning("No listings match the selected filters.")
#         return
#     col1, col2, col3 = st.columns(3)
#     col1.metric("Listings", f"{len(filtered):,}")
#     col2.metric("Average Price", f"{filtered['original_price'].mean():,.2f}")
#     col3.metric("Average Rating", f"{filtered['review_score'].mean():.2f}")
#     st.divider()
#     col1, col2 = st.columns(2)
#     with col1:
#         st.plotly_chart(px.histogram(filtered, x="original_price", nbins=50, title="Price Distribution"), use_container_width=True)
#     with col2:
#         st.plotly_chart(px.pie(filtered, names="room_type", title="Room Type Distribution"), use_container_width=True)
#     district_prices = filtered.groupby("location", as_index=False)["original_price"].mean()
#     st.plotly_chart(px.bar(district_prices.sort_values("original_price"), x="location", y="original_price", color="location", title="Average Price by District"), use_container_width=True)
#     col1, col2 = st.columns(2)
#     with col1:
#         st.plotly_chart(px.scatter(filtered, x="amenities_count", y="original_price", color="room_type", title="Amenities vs Price", opacity=0.5), use_container_width=True)
#     with col2:
#         st.plotly_chart(px.histogram(filtered, x="review_score", title="Review Score Distribution"), use_container_width=True)
#     st.plotly_chart(px.box(filtered, x="guest_capacity", y="original_price", title="Guest Capacity vs Listing Price"), use_container_width=True)
#     st.subheader("Filtered Dataset")
#     st.dataframe(filtered, use_container_width=True)
#     st.download_button("Download Filtered Dataset", filtered.to_csv(index=False), file_name="filtered_airbnb_listings.csv", mime="text/csv")


# def clustering_page():
#     st.title("K-Means Clustering Analysis")
#     st.write("Explore model performance, cluster distribution and Airbnb market segmentation.")
#     col1, col2, col3, col4 = st.columns(4)
#     col1.metric("Clusters", metadata["number_of_clusters"])
#     col2.metric("Silhouette Score", f"{metrics['Silhouette Score']:.4f}")
#     col3.metric("Davies-Bouldin", f"{metrics['Davies-Bouldin Index']:.4f}")
#     col4.metric("Calinski-Harabasz", f"{metrics['Calinski-Harabasz Index']:.2f}")
#     st.divider()
#     tab1, tab2, tab3, tab4 = st.tabs(["Elbow Method", "Model Evaluation", "PCA Visualization", "Cluster Profiles"])
#     with tab1:
#         fig = px.line(elbow, x="Number of Clusters", y="WCSS", markers=True, title="Elbow Method")
#         fig.add_vline(x=metadata["number_of_clusters"], line_dash="dash", line_color="red", annotation_text="Selected K")
#         st.plotly_chart(fig, use_container_width=True)
#         st.dataframe(elbow, use_container_width=True)
#     with tab2:
#         metric = st.selectbox("Select Evaluation Metric", ["Silhouette Score", "Davies-Bouldin Index", "Calinski-Harabasz Index", "WCSS"])
#         st.plotly_chart(px.line(evaluation, x="K", y=metric, markers=True, title=f"{metric} vs Number of Clusters"), use_container_width=True)
#         st.dataframe(evaluation, use_container_width=True)
#     with tab3:
#         view = st.radio("Visualization Type", ["2D PCA", "3D PCA"], horizontal=True)
#         if view == "2D PCA":
#             fig = px.scatter(data, x="PC1", y="PC2", color="segment", hover_data=["location", "room_type", "original_price"], opacity=0.6, title="2D Market Segmentation")
#         else:
#             fig = px.scatter_3d(data, x="PC1_3D", y="PC2_3D", z="PC3_3D", color="segment", opacity=0.6, title="3D Market Segmentation")
#             fig.update_traces(marker=dict(size=3))
#         st.plotly_chart(fig, use_container_width=True)
#         variance = metadata["pca_2d_variance"]
#         st.info(f"2D PCA retains {sum(variance) * 100:.2f}% of the transformed dataset variance.")
#     with tab4:
#         st.subheader("Market Segment Profiles")
#         st.dataframe(profiles, use_container_width=True)
#         st.plotly_chart(px.bar(profiles, x="segment", y="median_price", color="segment", title="Median Price by Market Segment"), use_container_width=True)
#         st.plotly_chart(px.bar(profiles, x="segment", y="market_share", color="segment", title="Market Segment Share (%)"), use_container_width=True)
#         st.download_button("Download Cluster Profiles", profiles.to_csv(index=False), file_name="cluster_profiles.csv", mime="text/csv")


# def prediction_page():
#     st.title("Predict Airbnb Market Segment")
#     st.write("Enter the characteristics of an Airbnb listing to identify its market segment.")
#     with st.form("prediction_form"):
#         col1, col2 = st.columns(2)
#         with col1:
#             price = st.number_input("Listing Price", min_value=0.01, value=150.0, step=10.0)
#             location = st.selectbox("Location", metadata["locations"])
#             room_type = st.selectbox("Room Type", metadata["room_types"])
#         with col2:
#             amenities = st.number_input("Number of Amenities", min_value=0, value=25, step=1)
#             rating = st.slider("Review Score", min_value=1.0, max_value=5.0, value=4.7, step=0.1)
#             capacity = st.number_input("Guest Capacity", min_value=1, value=4, step=1)
#         submitted = st.form_submit_button("Predict Market Segment", use_container_width=True)
#     if submitted:
#         st.info("Input form submitted successfully. Model integration will be added in Step 16.")


# pages = {"Home": home_page, "Data Analysis": analysis_page, "Clustering": clustering_page, "Prediction": prediction_page}
# pages[page]()
# st.divider()
# st.caption("Airbnb Listing Segmentation | Machine Learning Academic Project")




import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics.pairwise import euclidean_distances

BASE = Path(__file__).resolve().parent


@st.cache_resource
def load_model():
    return (joblib.load(BASE / 'models/airbnb_pipeline.pkl'),
            joblib.load(BASE / 'models/metadata.pkl'))


def parse_amenities(value):
    try:
        items = json.loads(value)
        return sorted({x.strip().lower() for x in items
                       if isinstance(x, str) and x.strip()}) if isinstance(items, list) else []
    except (TypeError, ValueError):
        return []


@st.cache_data
def load_data():
    data = pd.read_csv(BASE / 'dataset/recommendation_listings.csv')
    profiles = pd.read_csv(BASE / 'dataset/cluster_profiles.csv')
    data['has_review_score'] = data['has_review_score'].astype(str).str.lower().eq('true')
    data['amenities_list'] = data['amenities'].apply(parse_amenities)
    return data, profiles


def comparable_properties(data, pipeline, metadata, row):
    pre = pipeline.named_steps['preprocessor']
    mask = pre.get_feature_names_out() != 'num__price'
    vectors = pre.transform(data[metadata['selected_features']])[:, mask]
    query = pre.transform(row)[:, mask]
    distances = euclidean_distances(query, vectors)[0]
    result = data.assign(distance=distances).nsmallest(50, 'distance').copy()
    result['similarity_score'] = 100 / (1 + result['distance'])
    return result


def price_analysis(comparable, price):
    prices = comparable.head(20)['original_price']
    if len(prices) < 5:
        raise ValueError('At least five comparable listings are required.')
    median = prices.median()
    lower, upper = prices.quantile([.25, .75])
    status = ('Below Typical Price' if price < lower else
              'Above Typical Price' if price > upper else 'Within Typical Range')
    return median, lower, upper, status, 100 * (price - median) / median


def value_analysis(comparable, price, rating, amenities, capacity):
    peers = comparable.head(20)
    median_price = peers['original_price'].median()
    median_amenities = peers['amenities_count'].median()
    median_capacity = peers['guest_capacity'].median()
    scores = {
        'Price': 100 * median_price / (median_price + price),
        'Rating': None if rating is None else (rating - 1) / 4 * 100,
        'Amenities': min(100, 100 * amenities / median_amenities) if median_amenities > 0 else None,
        'Capacity': min(100, 100 * capacity / median_capacity) if median_capacity > 0 else None,
    }
    weights = {'Price': .4, 'Rating': .3, 'Amenities': .2, 'Capacity': .1}
    available = {k: v for k, v in scores.items() if v is not None}
    score = round(sum(v * weights[k] for k, v in available.items()) /
                  sum(weights[k] for k in available), 2)
    category = ('Excellent Value' if score >= 85 else 'Good Value' if score >= 70
                else 'Average Value' if score >= 50 else 'Poor Value')
    return score, category, available


def recommend_locations(data, budget, room, amenities, rating, capacity):
    matches = data[(data.original_price <= budget) & (data.room_type == room) &
                   (data.guest_capacity >= capacity) & (data.amenities_count >= amenities)].copy()
    if rating is not None:
        matches = matches[matches.has_review_score & (matches.review_score >= rating)].copy()
    if matches.empty:
        return pd.DataFrame()
    matches['actual_rating'] = matches.review_score.where(matches.has_review_score)
    result = matches.groupby('location').agg(
        matching_listings=('id', 'count'), median_price=('original_price', 'median'),
        average_rating=('actual_rating', 'mean'), average_amenities=('amenities_count', 'mean'))
    components = pd.DataFrame({
        'affordability': (1 - result.median_price / budget).clip(0, 1) * 100,
        'rating': (result.average_rating - 1) / 4 * 100,
        'amenities': (result.average_amenities / max(amenities, 1)).clip(0, 1) * 100,
        'count': result.matching_listings / result.matching_listings.max() * 100,
    })
    weights = pd.Series({'affordability': .4, 'rating': .25, 'amenities': .2, 'count': .15})
    result['location_score'] = components.mul(weights).sum(axis=1) / components.notna().mul(weights).sum(axis=1)
    return result.sort_values(['location_score', 'matching_listings'], ascending=False).head(3).reset_index()


def amenity_frequency(properties):
    counts = Counter(a for items in properties.amenities_list for a in items)
    return pd.DataFrame([(a, n, 100 * n / len(properties)) for a, n in counts.most_common()],
                        columns=['Amenity', 'Listings', 'Popularity (%)'])


def show_amenities(table):
    if table.empty:
        st.info('No matching amenities in this sample.')
    else:
        st.dataframe(table.head(10).round(2), hide_index=True, use_container_width=True)


def main():
    st.set_page_config(page_title='Airbnb Listing Segmentation', page_icon='🏠', layout='wide')
    st.title('Airbnb Listing Segmentation')
    st.caption('Intelligent Property Recommendation System | Barcelona, Spain')
    st.caption('Historical listing data • Prices in dataset currency units • Not live booking availability')
    try:
        pipeline, metadata = load_model()
        data, profiles = load_data()
    except Exception as exc:
        st.error(f'Could not load project files: {exc}')
        st.info('Run the training notebook and save the model and recommendation CSV files first.')
        st.stop()
    options = sorted({a for items in data.amenities_list for a in items})
    with st.form('property'):
        st.subheader('Enter property details')
        left, right = st.columns(2)
        with left:
            price = st.number_input('Nightly price / maximum budget', min_value=0.01, value=150.0)
            location = st.selectbox('District', metadata['locations'])
            room = st.selectbox('Room type', metadata['room_types'])
        with right:
            amenities = st.number_input('Amenities count', min_value=0, value=25, step=1)
            rating = st.number_input('Review score (0 = unknown)', min_value=0.0, max_value=5.0, value=4.7, step=.1)
            capacity = st.number_input('Guest capacity', min_value=1, value=4, step=1)
        existing = st.multiselect('Existing amenities (optional; select all known amenities)', options)
        submitted = st.form_submit_button('Analyze Property', type='primary', use_container_width=True)
    if not submitted:
        return
    if 0 < rating < 1:
        st.error('Enter a review score between 1 and 5, or 0 if unknown.')
        return
    if len(existing) > amenities:
        st.error('Selected amenities cannot exceed the amenities count.')
        return
    rating = rating or None
    row = pd.DataFrame([{'price': min(price, metadata['price_upper_bound']), 'location': location,
                         'room_type': room, 'amenities_count': amenities,
                         'review_score': metadata['median_rating'] if rating is None else rating,
                         'guest_capacity': capacity}])[metadata['selected_features']]
    try:
        cluster = int(pipeline.predict(row)[0])
        segment = metadata['cluster_mapping'][cluster]
        comparable = comparable_properties(data, pipeline, metadata, row)
        median, lower, upper, status, difference = price_analysis(comparable, price)
        score, category, components = value_analysis(comparable, price, rating, amenities, capacity)
        districts = recommend_locations(data, price, room, amenities, rating, capacity)
    except Exception as exc:
        st.error(f'Analysis failed: {exc}')
        return
    st.header('Property analysis')
    cols = st.columns(4)
    cols[0].metric('Market segment', segment)
    cols[1].metric('Estimated nightly price', f'{median:,.2f}')
    cols[2].metric('Value for money', f'{score:.2f}/100')
    cols[3].metric('Price difference', f'{difference:+.1f}%')
    st.write(f'**Price evaluation:** {status} | **Typical range:** {lower:,.2f} – {upper:,.2f}')
    st.write(f'**Value category:** {category}')
    st.caption('Price range is the middle 50% of 20 nearest listings (or fewer if unavailable). Value score is heuristic.')
    if rating is None:
        st.caption('Unknown rating is imputed for clustering and similarity, but excluded from value scoring and rating filters.')
    profile = profiles[profiles.cluster == cluster]
    if not profile.empty:
        with st.expander('Market segment characteristics'):
            st.dataframe(profile, hide_index=True, use_container_width=True)
    with st.expander('Value score breakdown'):
        st.bar_chart(pd.Series(components, name='Score'))
    st.subheader('Top 10 similar properties')
    display = comparable.head(10).copy()
    display['review_score'] = display.review_score.where(display.has_review_score)
    display = display[['name', 'location', 'room_type', 'original_price', 'review_score',
                       'guest_capacity', 'amenities_count', 'similarity_score', 'listing_url']].round(2)
    st.dataframe(display, hide_index=True, use_container_width=True,
                 column_config={'listing_url': st.column_config.LinkColumn('Airbnb link', display_text='Open listing')})
    st.caption('Similarity excludes price; results may differ in district or room type. Links may no longer be active.')
    st.subheader('Recommended districts')
    if districts.empty:
        st.info('No districts match all requirements. Try increasing your budget or relaxing preferences.')
    else:
        st.dataframe(districts.round(2), hide_index=True, use_container_width=True)
        st.plotly_chart(px.bar(districts, x='location', y='location_score', range_y=[0, 100],
                               labels={'location': 'District', 'location_score': 'Recommendation score'}), use_container_width=True)
    st.subheader('Amenity recommendations')
    popular = amenity_frequency(comparable)
    st.write(f'**Popular amenities among {len(comparable)} comparable listings**')
    show_amenities(popular)
    with st.expander('Amenities among highly rated properties (4.8+)'):
        highly_rated = comparable[comparable.has_review_score & (comparable.review_score >= 4.8)]
        st.caption(f'Sample: {len(highly_rated)} listings. Popularity does not establish causation.')
        show_amenities(amenity_frequency(highly_rated))
    if existing:
        st.write('**Potential additions not in your submitted list**')
        show_amenities(popular[(~popular.Amenity.isin(existing)) & (popular['Popularity (%)'] >= 50)])
    else:
        st.caption('Select existing amenities to receive potential addition suggestions.')


if __name__ == '__main__':
    main()

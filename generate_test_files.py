from pptx import Presentation

prs = Presentation()
# Slide 1: Title
slide_layout = prs.slide_layouts[0]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "Python RAG Application Testing"
subtitle.text = "Testing python-pptx loader and Groq LLM integration"

# Slide 2: Amazon EC2 details
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "Amazon EC2 Overview"
tf = body_shape.text_frame
tf.text = "Amazon Elastic Compute Cloud (Amazon EC2) provides scalable computing capacity in the AWS Cloud."
p = tf.add_paragraph()
p.text = "Using Amazon EC2 eliminates your need to invest in hardware up front, so you can develop and deploy AWS resources."

# Slide 3: FAISS Vectorstore details
slide_layout = prs.slide_layouts[1]
slide = prs.slides.add_slide(slide_layout)
shapes = slide.shapes
title_shape = shapes.title
body_shape = shapes.placeholders[1]
title_shape.text = "FAISS Vector Database"
tf = body_shape.text_frame
tf.text = "FAISS (Facebook AI Similarity Search) is a library for efficient similarity search and clustering of dense vectors."
p = tf.add_paragraph()
p.text = "It contains algorithms that search in sets of vectors of any size, up to ones that possibly do not fit in RAM."

prs.save("sample.pptx")
print("sample.pptx generated successfully!")

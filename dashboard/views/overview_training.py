"""Page script: Executive overview in the training-data part."""
from dashboard.context import current
from dashboard.views import executive

executive.render(current(), part="training")

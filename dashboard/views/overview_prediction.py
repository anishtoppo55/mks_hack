"""Page script: Executive overview in the prediction part."""
from dashboard.context import current
from dashboard.views import executive

executive.render(current(), part="prediction")

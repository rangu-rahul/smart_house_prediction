"""
WSGI config for smart_house project.

It exposes the WSGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/5.0/howto/deployment/wsgi/
"""

import os

from django.core.wsgi import get_wsgi_application

# Make sure 'smart_house' matches your folder name exactly!
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'smart_house.settings')

application = get_wsgi_application()



# pip install -r requirements.txt
# python manage.py migrate
#  python manage.py runserver
# pip install folium